use super::{
    Boundaries, Coroutine, JointMemoryShape, LiveError, Root, RunClaim, RunStart, RunStatement,
    TransactionProof, TransactionReject, TransactionStatement, TransactionVerifier,
    VerifierCircuit, VerifyTimings, ZERO, check_boundaries, check_joint_kind,
    verify_lane_ivc_compressed,
};
use std::collections::BTreeSet;
use std::time::Instant;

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

    fn append(
        &self,
        lanes: &mut [RegisteredLane<'_>],
        claims: &[RunClaim],
    ) -> Result<(), LiveError> {
        let starts = self.wasm.iter().map(|(_, s)| *s).chain([self.interleaving]);
        let mut boundaries = Vec::with_capacity(claims.len());
        for ((lane, start), claim) in lanes.iter_mut().zip(starts).zip(claims) {
            let circuit = lane.circuit;
            circuit.check_program(start)?;
            lane.steps = circuit.next_count(lane.steps, claim.steps as usize)?;
            let initial = circuit.initial(&start.ram, &start.initial)?;
            let terminal = circuit.terminal(claim)?;
            lane.history =
                JointMemoryShape::ordered_link(lane.history, initial, claim.steps, terminal);
            boundaries.push(Boundaries {
                names: &circuit.names,
                initial: &start.initial,
                terminal: &claim.final_state,
            });
        }
        if let Some(tx) = self.transaction {
            let (il, wasm) = boundaries.split_last().unwrap();
            check_boundaries(
                tx,
                self.wasm
                    .iter()
                    .zip(wasm)
                    .map(|((role, _), &run)| (Coroutine::from_packed(role.unwrap()), run)),
                *il,
            )
            .map_err(LiveError::Transaction)?;
        }
        Ok(())
    }
}

struct RegisteredLane<'a> {
    circuit: &'a VerifierCircuit,
    steps: u32,
    history: Root,
}

impl RegisteredLane<'_> {
    fn statement(&self) -> RunStatement<'_> {
        RunStatement {
            key: &self.circuit.key,
            steps: self.steps,
            z0: &ZERO,
            zn: &self.history,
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

    /// Parameter digests in execution order for independently checking the registered circuits.
    pub fn parameters(&self, statement: &Statement<'_>) -> Result<Vec<[u64; 4]>, LiveError> {
        Ok(self
            .circuits(statement)?
            .into_iter()
            .map(|c| c.key.lane_key().pp().words().map(|x| x.get()))
            .collect())
    }

    fn circuits(&self, statement: &Statement<'_>) -> Result<Vec<&VerifierCircuit>, LiveError> {
        let mut seen = BTreeSet::new();
        let mut circuits = Vec::with_capacity(statement.wasm.len() + 1);
        for (run, (role, start)) in statement.wasm.iter().enumerate() {
            if !role.is_some_and(|id| seen.insert(id)) {
                return Err(LiveError::Transaction(TransactionReject::Coroutine { run }));
            }
            let index = self.wasm_index(&start.geometry, &start.rom)?;
            circuits.push(&self.wasm[index]);
        }
        circuits.push(&self.interleaving);
        Ok(circuits)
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
        let mut lanes = self
            .circuits(first)?
            .into_iter()
            .map(|circuit| RegisteredLane {
                circuit,
                steps: 0,
                history: ZERO,
            })
            .collect::<Vec<_>>();
        if statements.len().checked_mul(lanes.len()) != Some(proof.runs.len()) {
            return Err(LiveError::Input(
                "the claim count differs from the number of runs",
            ));
        }
        for (statement, claims) in statements.iter().zip(proof.runs.chunks_exact(lanes.len())) {
            if !statement
                .wasm
                .iter()
                .map(|p| p.0)
                .eq(first.wasm.iter().map(|p| p.0))
            {
                return Err(LiveError::Input("a lane changed program or role"));
            }
            statement.append(&mut lanes, claims)?;
        }
        check_joint_kind(lanes.iter().map(|lane| lane.steps), &proof.joint)?;
        let statements = lanes
            .iter()
            .map(RegisteredLane::statement)
            .collect::<Vec<_>>();
        verify_lane_ivc_compressed(&self.pinned, &statements, &proof.joint)
            .map_err(|err| LiveError::Transaction(TransactionReject::Proof(err)))?;
        Ok(VerifyTimings {
            joint: start.elapsed(),
        })
    }
}
