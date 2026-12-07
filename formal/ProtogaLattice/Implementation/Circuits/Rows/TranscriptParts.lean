import ProtogaLattice.Implementation.Circuits.Rows.FoldParts
import ProtogaLattice.Implementation.Circuits.Gadgets.Sampler
import ProtogaLattice.Implementation.Circuits.Gadgets.Sponge
import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts
import ProtogaLattice.Proofs.Transcript.FiatShamir.Spec

/-!
# The step's transcript as a formal circuit: the parts that do not depend on the step

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 4a, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved them here from
`Circuit.Transcript` so that the stacked transcript (`Implementation.Circuits.Stack.Transcript`) builds on them
without the merged step's.

* Every payload a step absorbs is a list of field elements as 8-byte words, and for `q ≤ 2^64`
  `elemsOfBytes` gives the list back (`elemsOfBytes_bytesOfElems`). So the sponge absorbs the
  elements, and the bytes never enter the circuit. `eElems`, `rElems`, `vecElems`: an element of
  `E`, a ring element and a vector of them as elements (`encodeFq2_eq`, `encode_eq`,
  `encodeVec_eq`, `encodeRound_eq`).
* `opsV`: sponge operations on values, each request's elements in order. `pairE`: an element of
  `E` from two requested elements.
* DR-008's duplex on a transcript, on values: an absorb and a request (`run_absorb'`,
  `squeeze_oracle`, `run_squeeze'`), the samplers of `E` on requested elements (`sampleE_pairE`,
  `sampleEs_pairE`, `sampleE_take`) and the sum-check's rounds on DR-008's oracle
  (`scRounds_oracle`).
* `opsFC`: sponge operations on forms, 3c's absorb and squeeze; its rows give `opsV` on the values
  (`opsFC_sound`), it needs nothing of the assignment it starts from (`opsFC_noPre`), and its
  outputs depend only on its own columns and earlier ones (`opsFC_assumptions`, `OutDepends`).
* `eForms`, `rForms`, `vecForms`, `pairL`: an element of `E`, a ring element, a vector of them and
  an element of `E` from two requested forms, as forms (`map_rForms`, `map_vecForms`,
  `eval_pairL`).
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

variable {q : ℕ}

/-! ## Payloads as elements -/

theorem length_bytesOfElems (xs : List (Fin q)) :
    (Duplex.bytesOfElems xs).length = 8 * xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [show Duplex.bytesOfElems (x :: xs) = wordBytes 8 x.val ++ Duplex.bytesOfElems xs from rfl,
      List.length_append, length_wordBytes, ih, List.length_cons]
    omega

theorem bytesOfElems_append (xs ys : List (Fin q)) :
    Duplex.bytesOfElems (xs ++ ys) = Duplex.bytesOfElems xs ++ Duplex.bytesOfElems ys :=
  List.flatMap_append

theorem drop_bytesOfElems : ∀ (xs : List (Fin q)) (j : ℕ),
    (Duplex.bytesOfElems xs).drop (8 * j) = Duplex.bytesOfElems (xs.drop j)
  | [], j => by simp [Duplex.bytesOfElems]
  | x :: xs, 0 => rfl
  | x :: xs, j + 1 => by
    rw [show Duplex.bytesOfElems (x :: xs) = wordBytes 8 x.val ++ Duplex.bytesOfElems xs from rfl,
      Nat.mul_succ, Nat.add_comm, ← List.drop_drop, List.drop_left' (length_wordBytes 8 _),
      drop_bytesOfElems xs j, List.drop_succ_cons]

theorem take_bytesOfElems : ∀ (xs : List (Fin q)) (j : ℕ),
    (Duplex.bytesOfElems xs).take (8 * j) = Duplex.bytesOfElems (xs.take j)
  | [], j => by simp [Duplex.bytesOfElems]
  | x :: xs, 0 => by simp [Duplex.bytesOfElems]
  | x :: xs, j + 1 => by
    rw [show Duplex.bytesOfElems (x :: xs) = wordBytes 8 x.val ++ Duplex.bytesOfElems xs from rfl,
      Nat.mul_succ, Nat.add_comm, List.take_append, List.take_of_length_le
        (by rw [length_wordBytes]; omega), length_wordBytes, Nat.add_sub_cancel_left,
      take_bytesOfElems xs j, List.take_succ_cons]
    rfl

/-- For `q ≤ 2^64`, reading field elements back off their 8-byte words gives them back. -/
theorem elemsOfBytes_bytesOfElems [NeZero q] (hq : q ≤ 2 ^ 64) (xs : List (Fin q)) :
    Duplex.elemsOfBytes (Duplex.bytesOfElems xs) = xs := by
  unfold Duplex.elemsOfBytes
  apply List.ext_getElem
  · rw [List.length_map, List.length_range, length_bytesOfElems]
    omega
  · intro i _ h₂
    rw [List.getElem_map, List.getElem_range,
      show Duplex.bytesOfElems xs = xs.flatMap fun x => wordBytes 8 x.val from rfl,
      take_drop_flatMap_wordBytes xs i h₂, wordValue_wordBytes_val hq]
    exact Fin.ext (by rw [Fin.val_ofNat]; exact Nat.mod_eq_of_lt (Fin.isLt _))

/-- An element of `E` as its two coordinates, the constant one first. -/
def eElems {r : ℕ} (x : Fq2 q r) : List (Fin q) :=
  [x.re, x.im]

/-- A ring element as its `N` coefficients. -/
def rElems {N : ℕ} (x : RqC q N) : List (Fin q) :=
  List.ofFn x.coeff

/-- A vector of ring elements as their coefficients, in order. -/
def vecElems {k N : ℕ} (v : Fin k → RqC q N) : List (Fin q) :=
  (List.ofFn v).flatMap rElems

theorem encodeFn_bytesOfElems {α : Type} (g : α → List (Fin q)) (k : ℕ) (f : Fin k → α) :
    encodeFn (fun a => Duplex.bytesOfElems (g a)) k f =
      Duplex.bytesOfElems ((List.ofFn f).flatMap g) := by
  simp only [encodeFn, Duplex.bytesOfElems, List.flatMap_assoc]
  rw [List.flatMap_def, List.map_ofFn]
  rfl

theorem encodeFn_wordBytes (k : ℕ) (f : Fin k → Fin q) :
    encodeFn (fun a : Fin q => wordBytes 8 a.val) k f = Duplex.bytesOfElems (List.ofFn f) := by
  have := encodeFn_bytesOfElems (fun a : Fin q => [a]) k f
  simp only [Duplex.bytesOfElems, List.flatMap_cons, List.flatMap_nil, List.append_nil] at this
  rw [this, List.flatMap_singleton']
  rfl

theorem encodeFq2_eq {r : ℕ} (x : Fq2 q r) : encodeFq2 x = Duplex.bytesOfElems (eElems x) := by
  simp [encodeFq2, eElems, Duplex.bytesOfElems]

theorem encode_eq {m : ℕ} (x : RqC q m) : RqC.encode x = Duplex.bytesOfElems (rElems x) :=
  encodeFn_wordBytes _ _

theorem encodeVec_eq {k m : ℕ} (v : Fin k → RqC q m) :
    RqC.encodeVec v = Duplex.bytesOfElems (vecElems v) := by
  rw [RqC.encodeVec, vecElems, ← encodeFn_bytesOfElems]
  congr 1
  funext x
  exact encode_eq x

theorem encodeRound_eq {r k : ℕ} (c : Fin k → Fq2 q r) :
    encodeRound c = Duplex.bytesOfElems ((List.ofFn c).flatMap eElems) := by
  rw [encodeRound, ← encodeFn_bytesOfElems]
  rfl

/-! ## The sponge's operations on values -/

variable [NeZero q]

/-- Absorb `xs` on values, then the squeeze position full, as `RoK.Duplex.absorb` with the sponge's
permutation (`run_absorb`). -/
def absorbS (st : Duplex.State q) (xs : List (Fin q)) : Duplex.State q :=
  { xs.foldl absorbV st with squeezePos := Fin.last 12 }

/-- Sponge operations on values from `st`: each request's elements in order, and the state after. -/
def opsV : Duplex.State q → List (RoK.SpongeOp (Fin q)) → List (List (Fin q)) × Duplex.State q
  | st, [] => ([], st)
  | st, .absorb xs :: os => opsV (absorbS st xs) os
  | st, .squeeze k :: os =>
    ((squeezeVs st k).1 :: (opsV (squeezeVs st k).2 os).1, (opsV (squeezeVs st k).2 os).2)

theorem opsV_append : ∀ (st : Duplex.State q) (A B : List (RoK.SpongeOp (Fin q))),
    opsV st (A ++ B) = ((opsV st A).1 ++ (opsV (opsV st A).2 B).1, (opsV (opsV st A).2 B).2)
  | _, [], _ => rfl
  | st, .absorb xs :: A, B => opsV_append (absorbS st xs) A B
  | st, .squeeze k :: A, B => by
    simp only [List.cons_append, opsV, opsV_append _ A B]

theorem length_squeezeVs : ∀ (st : Duplex.State q) (k : ℕ), (squeezeVs st k).1.length = k
  | _, 0 => rfl
  | st, k + 1 => by rw [squeezeVs, List.length_cons, length_squeezeVs]

/-- An element of `E` from the elements `ys`: elements `2i` and `2i + 1`. -/
def pairE {r : ℕ} (ys : List (Fin q)) (i : ℕ) : Fq2 q r :=
  ⟨ys.getD (2 * i) 0, ys.getD (2 * i + 1) 0⟩

/-! ## DR-008's duplex on a transcript, on values -/

theorem requested_eq (sk : UInt8) {count : ℕ} (h : count < 2 ^ 32) :
    Duplex.requested (sk :: wordBytes 4 count) = sampleElems sk * count := by
  simp only [Duplex.requested, List.headD_cons, List.drop_one, List.tail_cons]
  rw [List.take_of_length_le (by rw [length_wordBytes]), wordValue_wordBytes,
    Nat.mod_eq_of_lt (by norm_num; omega)]

theorem step_absorb (acc : Duplex.State q × List (Fin q)) (label p : List UInt8) :
    Duplex.step Duplex.v1 acc ⟨.absorb, label, p⟩ = (absorbS acc.1 (Duplex.elemsOfBytes p), []) := by
  simp only [Duplex.step, Duplex.opOf, RoK.Duplex.step, RoK.OracleComp.run_map, run_absorb]
  rfl

theorem step_squeeze (acc : Duplex.State q × List (Fin q)) (label p : List UInt8) :
    Duplex.step Duplex.v1 acc ⟨.squeeze, label, p⟩ =
      ((squeezeVs acc.1 (Duplex.requested p)).2, (squeezeVs acc.1 (Duplex.requested p)).1) := by
  simp only [Duplex.step, Duplex.opOf, RoK.Duplex.step, RoK.OracleComp.run_map, run_squeeze]

theorem run_append (tag : Fin q × Fin q) (tr : Transcript) (o : Exec.Op) :
    Duplex.run Duplex.v1 tag (tr ++ [o]) = Duplex.step Duplex.v1 (Duplex.run Duplex.v1 tag tr) o := by
  rw [Duplex.run, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rfl

theorem run_absorb' (tag : Fin q × Fin q) (tr : Transcript) (label : String) (p : List UInt8) :
    Duplex.run Duplex.v1 tag (tr.absorb label p) =
      (absorbS (Duplex.run Duplex.v1 tag tr).1 (Duplex.elemsOfBytes p), []) := by
  rw [Transcript.absorb, run_append, step_absorb]

/-- A request on DR-008's oracle: the first `len` bytes of the requested elements, and the
transcript with the request. -/
theorem squeeze_oracle (tag : Fin q × Fin q) (tr : Transcript) (label : String) (sk : UInt8)
    (count len : ℕ) :
    tr.squeeze (Duplex.oracle Duplex.v1 tag) label sk count len =
      ((Duplex.bytesOfElems (squeezeVs (Duplex.run Duplex.v1 tag tr).1
          (Duplex.requested (sk :: wordBytes 4 count))).1).take len,
        tr ++ [⟨.squeeze, labelBytes label, sk :: wordBytes 4 count⟩]) := by
  simp only [Transcript.squeeze, Duplex.oracle, run_append, step_squeeze]

theorem run_squeeze' (tag : Fin q × Fin q) (tr : Transcript) (label : String) (sk : UInt8)
    (count : ℕ) :
    (Duplex.run Duplex.v1 tag (tr ++ [⟨.squeeze, labelBytes label, sk :: wordBytes 4 count⟩])).1 =
      (squeezeVs (Duplex.run Duplex.v1 tag tr).1 (Duplex.requested (sk :: wordBytes 4 count))).2 := by
  rw [run_append, step_squeeze]

/-! ## The samplers on requested elements -/

section Samplers

variable {r : ℕ}

theorem drop_take_two (ys : List (Fin q)) (i : ℕ) (h : 2 * i + 1 < ys.length) :
    (ys.drop (2 * i)).take 2 = [ys.getD (2 * i) 0, ys.getD (2 * i + 1) 0] := by
  rw [List.drop_eq_getElem_cons (by omega), List.drop_eq_getElem_cons (by omega),
    List.getD_eq_getElem _ _ (by omega), List.getD_eq_getElem _ _ h]
  rfl

theorem sampleE_pairE (hq : q ≤ 2 ^ 64) (ys : List (Fin q)) (i : ℕ) (h : 2 * i + 1 < ys.length) :
    sampleE q r (((Duplex.bytesOfElems ys).drop (16 * i)).take 16) = pairE ys i := by
  rw [show 16 * i = 8 * (2 * i) by ring, drop_bytesOfElems, show (16 : ℕ) = 8 * 2 from rfl,
    take_bytesOfElems, drop_take_two ys i h]
  rw [show Duplex.bytesOfElems [ys.getD (2 * i) 0, ys.getD (2 * i + 1) 0] =
      wordBytes 8 (ys.getD (2 * i) 0).val ++ wordBytes 8 (ys.getD (2 * i + 1) 0).val by
    simp [Duplex.bytesOfElems], sampleE_wordBytes hq]
  rfl

theorem sampleEs_pairE (hq : q ≤ 2 ^ 64) (k : ℕ) (ys : List (Fin q)) (h : ys.length = 2 * k) :
    sampleEs q r k ((Duplex.bytesOfElems ys).take (16 * k)) = fun i => pairE ys i.val := by
  rw [List.take_of_length_le (by rw [length_bytesOfElems]; omega)]
  funext i
  exact sampleE_pairE hq ys i (by omega)

theorem sampleE_take (hq : q ≤ 2 ^ 64) (ys : List (Fin q)) (h : ys.length = 2) :
    sampleE q r ((Duplex.bytesOfElems ys).take 16) = pairE ys 0 := by
  have := sampleE_pairE (r := r) hq ys 0 (by omega)
  rwa [Nat.mul_zero, List.drop_zero] at this

end Samplers

/-! ## The sum-check's rounds on DR-008's oracle read the requests' elements -/

section Challenges

variable {r : ℕ} (tag : Fin q × Fin q)

theorem run_foldl_absorb (L : List (String × List UInt8)) : ∀ tr : Transcript,
    (Duplex.run Duplex.v1 tag (L.foldl (fun tr x => tr.absorb x.1 x.2) tr)).1 =
      (opsV (Duplex.run Duplex.v1 tag tr).1 (L.map fun x => .absorb (Duplex.elemsOfBytes x.2))).2 := by
  induction L with
  | nil => intro tr; rfl
  | cons x L ih =>
    intro tr
    rw [List.foldl_cons, ih, run_absorb']
    rfl

theorem opsV_absorbs (L : List (List (Fin q))) :
    ∀ st : Duplex.State q, (opsV st (L.map .absorb)).1 = [] := by
  induction L with
  | nil => intro st; rfl
  | cons x L ih => intro st; exact ih _

/-- Each round on DR-008's oracle: absorb the message, then request two elements, the challenge. -/
theorem scRounds_oracle (hq : q ≤ 2 ^ 64) : ∀ (ms : List (List UInt8)) (tr : Transcript),
    (scRounds (q := q) (r := r) (Duplex.oracle Duplex.v1 tag) "sum/round" "sum/r" tr ms).1 =
      (opsV (Duplex.run Duplex.v1 tag tr).1
        (ms.flatMap fun m => [.absorb (Duplex.elemsOfBytes m), .squeeze 2])).1.map (pairE · 0) ∧
    (Duplex.run Duplex.v1 tag (scRounds (q := q) (r := r) (Duplex.oracle Duplex.v1 tag) "sum/round" "sum/r"
        tr ms).2).1 =
      (opsV (Duplex.run Duplex.v1 tag tr).1
        (ms.flatMap fun m => [.absorb (Duplex.elemsOfBytes m), .squeeze 2])).2
  | [], _ => ⟨rfl, rfl⟩
  | m :: ms, tr => by
    have hreq : Duplex.requested (kindE :: wordBytes 4 1) = 2 :=
      requested_eq kindE (by norm_num)
    obtain ⟨ih₁, ih₂⟩ := scRounds_oracle hq ms
      (tr.absorb "sum/round" m ++ [(⟨.squeeze, labelBytes "sum/r", kindE :: wordBytes 4 1⟩ : Exec.Op)])
    simp only [scRounds, squeeze_oracle, run_absorb', hreq, List.flatMap_cons, List.cons_append,
      List.nil_append, opsV, List.map_cons]
    rw [run_squeeze', run_absorb', hreq] at ih₁ ih₂
    refine ⟨?_, ih₂⟩
    rw [ih₁, sampleE_take hq _ (length_squeezeVs _ 2)]

theorem length_opsV_rounds : ∀ (st : Duplex.State q) (ms : List (List (Fin q))),
    (opsV st (ms.flatMap fun m => [.absorb m, .squeeze 2])).1.length = ms.length
  | _, [] => rfl
  | st, m :: ms => by
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, opsV, List.length_cons,
      length_opsV_rounds _ ms]

end Challenges

theorem pairE_nil {r : ℕ} : pairE (q := q) (r := r) [] 0 = 0 := rfl

theorem getD_outs_mid {α : Type} (a b g : α) (R T : List α) (d : α) {i : ℕ} (h : i < R.length) :
    ([a, b, g] ++ R ++ T).getD (3 + i) d = R.getD i d := by
  rw [List.getD_append _ _ _ _ (by simp; omega), List.getD_append_right _ _ _ _ (by simp)]
  simp

theorem getD_outs_tail {α : Type} (a b g : α) (R T : List α) (d : α) {k : ℕ} (h : R.length = k)
    (j : ℕ) : ([a, b, g] ++ R ++ T).getD (j + 3 + k) d = T.getD j d := by
  rw [List.getD_append_right _ _ _ _ (by simp; omega)]
  simp only [List.length_append, List.length_cons, List.length_nil, h]
  congr 1
  omega

/-! ## Sponge operations as a circuit -/

/-- A sponge operation's values at `env`. -/
def opEval (env : Env q) : RoK.SpongeOp (Lin q) → RoK.SpongeOp (Fin q)
  | .absorb xs => .absorb (xs.map (·.eval env))
  | .squeeze k => .squeeze k

/-- Sponge operations on forms from the state `st`, each permutation call through Poseidon2's
circuit: each request's forms in order, and the state after. -/
def opsFC : LState q → List (RoK.SpongeOp (Lin q)) →
    FormalCircuit q (List (List (Lin q)) × LState q)
  | st, [] => FormalCircuit.pureFC ([], st)
  | st, .absorb xs :: os => (absorbFC st xs).andThen fun st' => opsFC st' os
  | st, .squeeze k :: os =>
    (squeezeFC st k).andThen fun p => (opsFC p.2 os).mapOut fun o => (p.1 :: o.1, o.2)

/-- The operations' rows give `opsV` on the values. -/
theorem opsFC_sound : ∀ (ops : List (RoK.SpongeOp (Lin q))) (st : LState q) (n : ℕ) (env : Env q),
    (opsFC st ops).Spec n env →
      (((opsFC st ops).main.output n).1.map (·.map (·.eval env)),
        evalState env ((opsFC st ops).main.output n).2) =
        opsV (evalState env st) (ops.map (opEval env))
  | [], _, _, _, _ => rfl
  | .absorb xs :: os, st, n, env, h => by
    rw [opsFC] at h ⊢
    obtain ⟨ha, hr⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    rw [FormalCircuit.andThen_output, opsFC_sound os _ _ env hr, absorbFC_sound xs st n env ha]
    rfl
  | .squeeze k :: os, st, n, env, h => by
    rw [opsFC] at h ⊢
    obtain ⟨hs, hr⟩ := (FormalCircuit.andThen_spec _ _ n env).mp h
    have ih := opsFC_sound os _ _ env hr
    have hsq := squeezeFC_sound k st n env hs
    rw [FormalCircuit.andThen_output, FormalCircuit.mapOut_output]
    simp only [List.map_cons, opEval, opsV, ← hsq, ← ih]

/-- What the operations' forms depend on: every absorbed form below `n`. -/
def OpsDepend (ops : List (RoK.SpongeOp (Lin q))) (n : ℕ) : Prop :=
  ∀ xs, RoK.SpongeOp.absorb xs ∈ ops → ∀ x ∈ xs, x.DependsBelow n

/-- Requested forms and a state that depend only on the columns below `m`. -/
def OutDepends (o : List (List (Lin q)) × LState q) (m : ℕ) : Prop :=
  (∀ l ∈ o.1, ∀ f ∈ l, f.DependsBelow m) ∧ StateDepends o.2 m

theorem opsFC_assumptions : ∀ (ops : List (RoK.SpongeOp (Lin q))) (st : LState q) (n : ℕ),
    StateDepends st n → OpsDepend ops n →
      (opsFC st ops).Assumptions n ∧
        OutDepends ((opsFC st ops).main.output n) ((opsFC st ops).main.next n)
  | [], _, _, h, _ => ⟨trivial, fun _ hl => absurd hl List.not_mem_nil, h⟩
  | .absorb xs :: os, st, n, h, hops => by
    rw [opsFC]
    exact FormalCircuit.andThen_assume (D₁ := fun st' m => StateDepends st' m)
      (absorbFC_assumptions xs st n h fun x hx => hops xs (List.mem_cons_self ..) x hx)
      fun st' m hm hst => opsFC_assumptions os st' m hst fun ys hys y hy =>
        (hops ys (List.mem_cons_of_mem _ hys) y hy).mono hm
  | .squeeze k :: os, st, n, h, hops => by
    rw [opsFC]
    exact FormalCircuit.andThen_assume
      (D₁ := fun p m => (∀ f ∈ p.1, f.DependsBelow m) ∧ StateDepends p.2 m)
      ⟨squeezeFC_assumptions k st n h, squeezeFC_depends k st n h⟩
      fun p m hm hp => by
        obtain ⟨ha, ho⟩ := opsFC_assumptions os p.2 m hp.2 fun ys hys y hy =>
          (hops ys (List.mem_cons_of_mem _ hys) y hy).mono hm
        refine ⟨ha, fun l hl f hf => ?_, ho.2⟩
        rcases List.mem_cons.mp hl with rfl | hl
        · exact (hp.1 f hf).mono ((opsFC p.2 os).le_next m)
        · exact ho.1 l hl f hf

theorem opsFC_noPre : ∀ (ops : List (RoK.SpongeOp (Lin q))) (st : LState q), (opsFC st ops).NoPre
  | [], _ => fun _ _ => trivial
  | .absorb xs :: os, st => by
    rw [opsFC]
    exact FormalCircuit.andThen_noPre (absorbFC_pre xs st) fun _ => opsFC_noPre os _
  | .squeeze k :: os, st => by
    rw [opsFC]
    exact FormalCircuit.andThen_noPre (squeezeFC_pre k st) fun p => opsFC_noPre os p.2

/-! ## Elements of `E`, ring elements and vectors as forms -/

section Forms

variable (r : ℕ) {κ ℓ₀ ℓ₁ kl kh n t w : ℕ}

/-- An element of `E` as its two coordinates' forms. -/
def eForms (x : ELin q) : List (Lin q) :=
  [x.re, x.im]

/-- A ring element as its coefficients' forms. -/
def rForms {m : ℕ} (x : RLin q m) : List (Lin q) :=
  List.ofFn x

/-- A vector of ring elements as their coefficients' forms, in order. -/
def vecForms {k m : ℕ} (v : Fin k → RLin q m) : List (Lin q) :=
  (List.ofFn v).flatMap rForms

theorem map_rForms {m : ℕ} (env : Env q) (x : RLin q m) :
    (rForms x).map (·.eval env) = rElems (x.eval env) := by
  rw [rForms, rElems, List.map_ofFn]
  congr 1
  funext i
  simp [RLin.eval, RqC.ofFn, RqC.coeff]

theorem map_vecForms {k m : ℕ} (env : Env q) (v : Fin k → RLin q m) :
    (vecForms v).map (·.eval env) = vecElems fun i => (v i).eval env := by
  have h : (List.ofFn fun i => (v i).eval env) = (List.ofFn v).map (RLin.eval · env) := by
    rw [List.map_ofFn]
    rfl
  simp only [vecForms, vecElems, List.map_flatMap, map_rForms, h, List.flatMap_map]

theorem getD_map_eval (ys : List (Lin q)) (k : ℕ) (env : Env q) :
    (ys.map (·.eval env)).getD k 0 = (ys.getD k 0).eval env := by
  simpa using List.getD_map ys (0 : Lin q) (n := k) (·.eval env)

theorem getD_map_lists (L : List (List (Lin q))) (k : ℕ) (env : Env q) :
    (L.getD k []).map (·.eval env) = (L.map (·.map (·.eval env))).getD k [] := by
  simpa using (List.getD_map L ([] : List (Lin q)) (n := k) (·.map (·.eval env))).symm

theorem Lin.getD_depends {ys : List (Lin q)} {m : ℕ} (h : ∀ y ∈ ys, y.DependsBelow m) (k : ℕ) :
    (ys.getD k 0).DependsBelow m := by
  by_cases hk : k < ys.length
  · rw [List.getD_eq_getElem _ _ hk]
    exact h _ (List.getElem_mem hk)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact Lin.dependsBelow_zero m

/-- An element of `E` from the forms `ys`: forms `2i` and `2i + 1`. -/
def pairL (ys : List (Lin q)) (i : ℕ) : ELin q :=
  ⟨ys.getD (2 * i) 0, ys.getD (2 * i + 1) 0⟩

theorem eval_pairL (ys : List (Lin q)) (i : ℕ) (env : Env q) :
    ((pairL ys i).eval env : Fq2 q r) = pairE (ys.map (·.eval env)) i := by
  simp only [pairL, ELin.eval, pairE, getD_map_eval]

end Forms

/-! ## Forms at v1's modulus -/

local notation "Q" => Params.v1Modulus

theorem neZero_64 : NeZero (64 : ℕ) :=
  ⟨by norm_num⟩

theorem evalState_init (tag : Fin q × Fin q) (env : Env q) :
    evalState env (RoK.Duplex.init (rootForms tag) : LState q) = Duplex.init tag := by
  simp only [evalState, RoK.Duplex.init, evalBlock, rootForms, Lin.eval_ofConst, Duplex.init]
  congr

section Transcript

variable {κ ℓ₀ ℓ₁ kl kh n t w : ℕ} (params : List ℕ)

theorem modulus_le_pow64 : Q ≤ 2 ^ 64 := by
  rw [Params.v1Modulus]
  norm_num

theorem eFormsList_depends {k : ℕ} {v : Fin k → ELin Q} {m : ℕ} (h : ∀ i, (v i).DependsBelow m) :
    ∀ f ∈ (List.ofFn v).flatMap eForms, f.DependsBelow m := by
  intro f hf
  obtain ⟨y, hy, hf⟩ := List.mem_flatMap.mp hf
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hy
  simp only [eForms, List.mem_cons, List.not_mem_nil, or_false] at hf
  rcases hf with rfl | rfl
  · exact (h i).1
  · exact (h i).2

theorem pairL_depends {ys : List (Lin Q)} {m : ℕ} (h : ∀ y ∈ ys, y.DependsBelow m) (i : ℕ) :
    (pairL ys i).DependsBelow m :=
  ⟨Lin.getD_depends h _, Lin.getD_depends h _⟩

theorem getD_lists_depends {L : List (List (Lin Q))} {m : ℕ} (h : ∀ l ∈ L, ∀ f ∈ l, f.DependsBelow m)
    (k : ℕ) : ∀ f ∈ L.getD k [], f.DependsBelow m := by
  by_cases hk : k < L.length
  · rw [List.getD_eq_getElem _ _ hk]
    exact h _ (List.getElem_mem hk)
  · rw [List.getD_eq_default _ _ (by omega)]
    exact fun _ hf => absurd hf List.not_mem_nil

end Transcript

end ProtogaLattice.Exec.Circuit
