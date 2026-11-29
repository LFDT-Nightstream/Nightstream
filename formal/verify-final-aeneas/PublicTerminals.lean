import PublicReplay
import PackageTotal
import PackageInputs
import PackageMain

open Aeneas Aeneas.Std nightstream ns_compress
open Nightstream Nightstream.TranscriptEvents CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open lifecycle.bounded_depth.compression.BoundedDepth
open neo_reductions.engines

namespace RecursiveTrace

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable def DeliveredMatrix (self : BoundedDepth) (slots : List (ClaimRows.CE × U64)) (pc : U64)
    (p : Proof) (st : Slice Statement) (shape : layout.Layout)
    (e : verifier.Evaluations) (terms : ClaimRows.Coord) (claims : List NightstreamFPrime.Export.BoundedDepth.CompressionSponge.Claim) : Prop :=
  ∃ (size : shape.cells.val.length = slots.length+1) (order : st.val.length = slots.length+1)
    (rows : (i : Fin (slots.length+1)) → ClaimedSumReplay.Row (st.val.get (i.cast order.symm)))
    (xi : e.challenges.xi.val.length = slots.length) (lam : e.challenges.lambda.val.length = slots.length)
    (beta : e.challenges.beta.val.length = shape.table_witness_vars.val),
    (∀ i, ∃ c, claims[i.val]? = some c ∧ (rows i).Encodes c) ∧
    ∀ (outside : Verifier.Factored NightstreamFPrime.Spec.F) (key : ℕ → ℕ → ℕ → NightstreamFPrime.Spec.F) (freshXi freshLam : K),
      let depths := fun (i : Fin slots.length) => (slots.get i).2.val
      let rel := MatrixStorage.family self outside
      let which := fun (i : Fin (slots.length+1)) => (st.val.get (i.cast order.symm)).rows.index.val
      let P := Production.params key (fun i => (rel (which i)).matrices) depths (TerminalLayout.forSlots shape size)
      decodeNative terms = Verifier.matrixTrue P (fun i => (rows i).values)
        (ClaimedSumModel.challenges e.challenges xi lam beta freshXi freshLam) (e.rho.val.map decodeNative) ∧
      MatrixStorage.MainEquation p e size order rows xi lam beta key rel pc depths freshXi freshLam

theorem public_verify_final_terminals {c engine bits v} (caller : circuit.State)
    (key : circuit.CompressionKey) (proof : circuit.FinalProof) {steps : lifecycle.bounded_depth.compression.Steps}
    (setup : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (success : circuit.Verifier.verify_final v caller key proof = .ok (.Ok ()))
    (recursive : proof.steps = some steps) :
    ∃ slots fresh output statements blocks shape post finish e claims,
      final_slots v.lifecycle caller.iteration steps = .ok (.Ok slots) ∧
      final_fresh_claims v.lifecycle key caller.iteration caller.z0 caller.current steps slots.deref = .ok (.Ok (fresh, output)) ∧
      compression_statements v.lifecycle steps.pc slots.deref output = .ok statements ∧
      (∃ size : statements.val.length = slots.val.length + 1, ∀ i : Fin (slots.val.length + 1),
        let s := statements.val.get (i.cast size.symm)
        s.rows.index.val = TerminalMatrix.which steps.pc i ∧ ∃ r,
          v.lifecycle.relations.index_usize s.rows.index = .ok r ∧ Relation.physical_rows r = .ok s.rows.physical) ∧
      MatrixStorage.PackageRows v.lifecycle statements.deref ∧
      slots.val.length ≤ 2 ∧
      (∃ o : TerminalGuards.Operands e shape statements.deref steps.argument,
        MatrixDispatch.PhysicalPass statements.deref o.uses e.challenges o.matrices ∧
        (∀ outside, MatrixDispatch.IdealWeights slots.val.length statements.deref shape e o.uses
          (MatrixStorage.family v.lifecycle outside)) ∧
        MatrixStorage.Workers v.lifecycle statements.deref o.uses e.challenges o.matrices ∧
        MatrixStorage.AcceptedInputs statements.deref e o.uses ∧
        DeliveredMatrix v.lifecycle slots.val steps.pc steps.argument statements.deref shape e o.matrices claims) ∧
      (∃ params rows input running out profile,
        (input : Slice FreshReplay.Input).val = [fresh] ∧ (running : Slice FreshReplay.Output).val = [] ∧
        (out : Slice FreshReplay.Output).val = [output] ∧
        optimized_engine.verify.optimized_verify_with_profile SpongeAbsorb.zero params rows input running out steps.pi_ccs profile =
          .ok (.Ok true, post)) ∧
      key.blocks = .ok blocks ∧ ns_compress.layout statements.deref blocks = .ok (.Ok shape) ∧
      verifier.read_evaluations post key statements.deref steps.argument shape = .ok (.Ok e, finish) ∧
      (∃ startTime durations, e.check startTime shape statements.deref steps.argument = .ok (.Ok durations)) ∧
      EvaluationTrace post finish key statements.deref steps.argument shape e ∧
      SumcheckGame.Both statements.deref steps.argument shape e ∧
      List.Forall₂ TypedReplay.FromStatement statements.val claims ∧
      TerminalReplay.AtPoint slots.val statements.deref claims steps.argument shape e := by
  obtain ⟨_, _, _, _, path⟩ := public_verify_final_replay v caller key proof success
  rw [recursive] at path
  obtain ⟨slots, fresh, out, params, rows, input, running, outputs, profile, _, st, post, finish,
    hslots, hfresh, _, _, hi, hr, ho, _, _, _, _, _, _, built, verified, _, _, _, replayed⟩ := path
  obtain ⟨_, _, _, _, _, blocks, shape, _, e, _, _, _, _, _, _, _, _, hb, hs, _, read,
    checked, _, tags, trace, both, _, _, _, _, _, _, _, _, rest⟩ := replayed
  obtain ⟨_, _, _, _, claims, _, sources, _, _, _, terminal, _⟩ := rest
  have atPoint := terminal c engine bits v setup rfl
  obtain ⟨o, size, dims, sourceRows, xi, lam, beta, encoded, _⟩ := atPoint
  have selected := MatrixDispatch.selected_of_public hslots built
  have storage := MatrixStorage.ofSelected selected
  have pass := MatrixDispatch.physicalPass selected hs o.madeUses o.matrixAt
  have workers := MatrixStorage.workers hslots built hs storage (MatrixStorage.widthsOrdered dims.statements sourceRows) pass
  have inputs : MatrixStorage.AcceptedInputs st.deref e o.uses := MatrixStorage.acceptedInputs selected hs o
  have delivered : DeliveredMatrix v.lifecycle slots.val steps.pc steps.argument st.deref shape e o.matrices claims := by
    refine ⟨size,dims.statements,sourceRows,xi,lam,beta,encoded,?_⟩
    intro outside key freshXi freshLam
    dsimp only
    let depths := fun (i : Fin slots.val.length) => (slots.val.get i).2.val
    have equality := MatrixStorage.matrixTrue hslots built hs o pass workers size dims.statements sourceRows xi lam beta
      inputs outside key depths freshXi freshLam
    have bounds := acceptedBounds hslots (TerminalStatements.of_source built) hs c engine bits v setup rfl size
    exact ⟨equality, MatrixStorage.packageMain hslots built o read size dims sourceRows xi lam beta tags depths
      bounds key outside freshXi freshLam equality⟩
  refine ⟨slots, fresh, out, st, blocks, shape, post, finish, e, claims, hslots, hfresh, built,
    MatrixDispatch.circuitRows hslots built, storage, MatrixDispatch.atMostTwo hslots built,
    ⟨o, pass, fun outside => ⟨size, dims.statements, sourceRows, xi, lam, beta,
      fun key => MatrixDispatch.idealGroups o pass size dims.statements sourceRows xi lam beta key
        (MatrixStorage.family v.lifecycle outside)⟩,
      workers, inputs, delivered⟩,
    ⟨params, rows, input, running, outputs, profile, hi, hr, ho, verified⟩, hb, hs, read, checked, trace, both, ?_,
    terminal c engine bits v setup rfl⟩
  simpa only [alloc.vec.Vec.deref, Slice.from_val] using sources

end RecursiveTrace

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_terminals
  let base ← liftCoreM <| collectAxioms ``RecursiveTrace.public_verify_final_replay
  let extra := deps.toList.filter (!base.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in public_verify_final_terminals: {extra}"
