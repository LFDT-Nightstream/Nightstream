import ProtogaLattice.Proofs.Compression.Fresh.Direct.Reference
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript

/-!
# Registered DirectFresh proofs on the kind-17 transcript

The same packed witness determines all the fresh round messages and the five named
evaluations per run. ScalarRounds continues from the resulting transcript state.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered

open Lane Lane.CompressedArgument Lane.DirectFile.Fresh ProtogaLattice.Compression.Lib

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {budget : ℕ} (r : Registered budget) (W : ℕ → ZMod Params.v1Modulus)

def fileProfile (bytes : ℕ) : DirectFile.Profile :=
  ⟨List.ofFn r.split.n, r.profile.wVars, bytes⟩

theorem fileProfile_rounds (bytes : ℕ) :
    (r.fileProfile bytes).rounds = (List.finRange r.groups).map r.split.n := by
  simp [fileProfile,List.finRange,List.map_ofFn,Function.comp_def]

def send (T : ∀ g, Fin (r.split.m g) × Option (Fin 5) → ℕ → E)
    (g : Fin r.groups) : Send (r.split.n g) := fun α γ β point =>
  Reference.tail (r.laneFlags g) (T g) α γ β point

noncomputable def endValue (g : Fin r.groups) : Truth (r.split.n g) :=
  (r.batches g).truth (r.columns g W)

theorem send_correct (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars)
    (g : Fin r.groups) :
    Correct (r.send (fun i => r.columns i W) g) (r.endValue W g) where
  start := r.truth_zero g W clear
  step := by
    intro α γ β point short value full
    exact r.restore_tail g W α γ β point short

variable {bytes : ℕ} {valid : Bytes → Bool}
  (f : DirectFile.File r.k (r.fileProfile bytes) valid)

def inputs (i : Fin r.k) : CompressedPrefix.State :=
  fun j => (r.header i).state (Fin.castAdd 4 j)

noncomputable def runInputs (i : Fin r.k) :=
  DirectFile.runWords (r.circuits.lane i).ppElems (r.batch.registry.statements i) (r.inputs i)

abbrev Sender := ∀ g : Fin r.groups, Send (r.split.n g)

noncomputable def generatedBy (sender : r.Sender) : Output :=
  let s := DirectFile.start (r.fileProfile bytes) r.batch.key (List.ofFn r.runInputs)
    f.witnessCommitment.val.2.val
  DirectFile.Fresh.batches (width := r.split.n) sender s (List.finRange r.groups)

noncomputable def generated : Output :=
  r.generatedBy f (r.send (fun i => r.columns i W))

/-- The named evaluations use the private part of each linear form at the point actually
drawn for its group. The verifier adds its known public part. -/
noncomputable def namedAt (bs : List DirectFile.Batch) (c : Fin r.k) (e : Fin 5) : E :=
  let point := (bs[(r.split.group c).val]?.map DirectFile.Batch.rho).getD []
  cubeSum r.profile.wVars fun x => RegisteredLanes.embedTable W x *
    mle point (fun i => r.weights c e i x)

noncomputable def freshBy (sender : r.Sender) : DirectFile.File r.k (r.fileProfile bytes) valid :=
  fill (width := r.split.n) sender (List.finRange r.groups)
    (r.fileProfile_rounds bytes) (r.namedAt W) r.batch.key r.runInputs { f with input := r.inputs }

noncomputable def withFresh : DirectFile.File r.k (r.fileProfile bytes) valid :=
  r.freshBy W f (r.send (fun i => r.columns i W))

theorem fresh_fields :
    let sent := r.withFresh W f
    (∀ i (j : Fin 4), (r.header i).state (Fin.castAdd 4 j) = sent.input i j) ∧
    List.ofFn sent.fresh = (r.generated W f).wire ∧
    sent.named = r.namedAt W (r.generated W f).batches :=
  ⟨fun _ _ => rfl, fill_fields (width := r.split.n)
    (r.send (fun i => r.columns i W)) (List.finRange r.groups) (r.fileProfile_rounds bytes)
    (r.namedAt W) r.batch.key r.runInputs { f with input := r.inputs }⟩

noncomputable def record (out : BatchResults r.batches) (g : Fin r.groups) : DirectFile.Batch :=
  ⟨List.ofFn (out g).1, (out g).2.1, (out g).2.2.1, (out g).2.2.2.1, (out g).2.2.2.2⟩

theorem results {bs : List DirectFile.Batch}
    (checked : List.Forall₂ (Matches (width := r.split.n) (r.endValue W)) (List.finRange r.groups) bs) :
    ∃ out : BatchResults r.batches, bs = List.ofFn (r.record out) ∧
      ∀ g, (out g).2.2.2.1.length = r.split.n g ∧
        (out g).2.2.2.2 = (r.batches g).truth (r.columns g W) (out g).1 (out g).2.1 (out g).2.2.1
          (out g).2.2.2.1 := by
  obtain ⟨length,each⟩ := List.forall₂_iff_get.mp checked
  rw [List.length_finRange] at length
  let b := fun i : Fin r.groups => bs[i.val]'(length ▸ i.isLt)
  have good (i : Fin r.groups) : Matches (width := r.split.n) (r.endValue W) i (b i) := by
    have h := each i.val (by simp) (by rw [← length]; exact i.isLt)
    simp only [List.get_eq_getElem,List.getElem_finRange] at h
    exact h
  unfold Matches at good
  choose α a len eq using good
  let out : BatchResults r.batches := fun i => (α i,(b i).gamma,(b i).beta,(b i).rho,(b i).value)
  refine ⟨out,?_,fun g => ⟨len g,eq g⟩⟩
  apply List.ext_getElem
  · rw [List.length_ofFn,length]
  intro i hi hj
  rw [List.getElem_ofFn]
  let g : Fin r.groups := ⟨i,by rw [length]; exact hi⟩
  change b g = ⟨List.ofFn (α g),(b g).gamma,(b g).beta,(b g).rho,(b g).value⟩
  rw [← a g]

private theorem named_eq (out : BatchResults r.batches) (c : Fin r.k) (e : Fin 5) :
    r.namedAt W (List.ofFn (r.record out)) c e =
      cubeSum r.profile.wVars (fun x => RegisteredLanes.embedTable W x *
        scalarWeights r.batches r.split.group r.weights out c e x) := by
  unfold namedAt
  rw [List.getElem?_eq_getElem (by simp), List.getElem_ofFn]
  rfl

theorem terminal_eq (out : BatchResults r.batches) (g : Fin r.groups)
    (length : (out g).2.2.2.1.length = r.split.n g) :
    terminal (r.batches g) (out g) (r.namedAt W (List.ofFn (r.record out))) =
      (r.batches g).truth (r.columns g W) (out g).1 (out g).2.1 (out g).2.2.1 (out g).2.2.2.1 := by
  unfold terminal DirectBatch.truth
  have finish := combTruth_final ((r.batches g).tables (r.columns g W) (out g).1)
    ((r.batches g).combination (out g).2.1 (out g).2.2.1) (out g).2.2.2.1
  change (out g).2.2.2.1.length = (r.batches g).n at length
  rw [length] at finish
  rw [finish]
  apply congrArg (fun z => MvPolynomial.eval z _)
  funext s
  cases s with
  | none => exact (mle_eqAt _ _ (length.trans List.length_ofFn.symm)).symm
  | some p =>
    rcases p with ⟨j, _ | e⟩
    · change mle _ _ + 0 = mle _ (fun i => _ + (0 : E))
      simp
    · change mle _ _ + r.namedAt W (List.ofFn (r.record out)) (r.split.run g j) e =
        mle _ (fun i => _ + cubeSum r.profile.wVars
        (fun x => RegisteredLanes.embedTable W x * r.weights (r.split.run g j) e i x))
      rw [mle_add, mle_weighted, named_eq]
      have route := congrArg (fun i => (out i).2.2.2.1) (r.split.routes g j)
      simp only [scalarWeights]
      rw [show (out (r.split.group (r.split.run g j))).2.2.2.1 = (out g).2.2.2.1 from route]

/-- A nonempty registration with the prescribed main and commitment lengths
round-trips through the kind-17 file reader. -/
theorem read_fresh (pos : 0 < r.k) (main : f.main.1.val = r.profile.wVars)
    (size : f.witnessCommitment.val.1.val = bytes) :
    let sent := r.withFresh W f
    DirectFile.read (r.fileProfile bytes) valid r.batch.registry.statements
      (DirectFile.header ++ (DirectFile.codec r.k (r.fileProfile bytes) valid).encode sent) = some sent :=
  (DirectFile.canonical _ _ _ _ _).mpr ⟨rfl,⟨pos,r.one⟩,main,size⟩

/-- Replaying the produced block from the registered public inputs returns the same
batches, and every fresh terminal equation holds with the five generated claims. -/
theorem replay_fresh (clear : Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars) :
    let sent := r.withFresh W f
    ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
        r.batch.registry.statements sent = some d ∧
      d.fresh = (r.generated W f).batches ∧ d.fresh = List.ofFn (r.record out) ∧
      ∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named := by
  obtain ⟨d,pass,bs,ok⟩ := replay_fill (width := r.split.n)
    (r.send (fun i => r.columns i W)) (r.endValue W) (r.send_correct W clear)
    (List.finRange r.groups) (r.fileProfile_rounds bytes) (r.namedAt W) r.batch.key r.runInputs { f with input := r.inputs }
  obtain ⟨out,ordered,correct⟩ := r.results W ok
  refine ⟨d,out,pass,bs,ordered,?_⟩
  intro g
  have eq : (r.generated W f).batches = List.ofFn (r.record out) := bs.symm.trans ordered
  change _ = terminal _ _ (r.namedAt W (r.generated W f).batches)
  rw [eq, r.terminal_eq W out g (correct g).1]
  exact (correct g).2

end ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered
