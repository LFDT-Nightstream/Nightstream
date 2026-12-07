import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Fork

/-! # Fold residual coefficients before the selected ring reply -/

namespace ProtogaLattice.Exec.IVC.CheckpointRingCausal
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport HistoryAddressPrefixes HistoryFoldCollision CheckpointRoundCausal CheckpointRingFork CheckpointJointSum OracleComp
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

theorem vec_inj {n : ℕ} {x y : Fin n → RqC Params.v1Modulus 64} (e : RqC.encodeVec x = RqC.encodeVec y) : x = y := by
  apply Option.some.inj
  rw [← RqC.decodeVec_encodeVec (by decide : Params.v1Modulus ≤ 2^64) x,← RqC.decodeVec_encodeVec (by decide : Params.v1Modulus ≤ 2^64) y,e]

theorem alpha_prefix (f g : File a seed) (h : addr a seed .alpha f = addr a seed .alpha g) :
    addr a seed .sigma f = addr a seed .sigma g ∧ f.proof.F = g.proof.F := by
  have cut := congrArg (fun tr : Transcript => tr.dropLast.dropLast.dropLast) h
  have pre : addr a seed .sigma f = addr a seed .sigma g := by simpa [addr] using cut
  refine ⟨pre,vec_inj ?_⟩
  change addr a seed .sigma f ++ _ = addr a seed .sigma g ++ _ at h
  simpa [pre,absorb] using h

theorem compatible (p : Point) (f g : File a seed) (h : addr a seed p f = addr a seed p g) :
    CheckpointValueAddress.addr a seed f = CheckpointValueAddress.addr a seed g ∧ f.proof.Y1 = g.proof.Y1 ∧ f.proof.Y0 = g.proof.Y0 := by
  have sigma : addr a seed .sigma f = addr a seed .sigma g := by cases p with
    | sigma => exact h
    | alpha => exact (alpha_prefix a seed f g h).1
  have cut := congrArg (fun tr : Transcript => tr.dropLast.dropLast) sigma
  have pre : CheckpointValueAddress.addr a seed f = CheckpointValueAddress.addr a seed g := by simpa [addr] using cut
  have bytes : f.proof.claimBytes = g.proof.claimBytes := by simpa [addr,pre,absorb] using sigma
  have split (x y : Fin 2 → RqC Params.v1Modulus 64) : (RqC.encodeVec x ++ RqC.encodeVec y).take 1024 = RqC.encodeVec x ∧
      (RqC.encodeVec x ++ RqC.encodeVec y).drop 1024 = RqC.encodeVec y := by
    rw [← show (RqC.encodeVec x).length = 1024 from RqC.length_encodeVec x,List.take_left,List.drop_left]
    exact ⟨rfl,rfl⟩
  have l := congrArg (List.take 1024) bytes
  have r := congrArg (List.drop 1024) bytes
  simp only [StackProof.claimBytes,(split _ _).1] at l
  simp only [StackProof.claimBytes,(split _ _).2] at r
  exact ⟨pre,vec_inj l,vec_inj r⟩

theorem before (p : Point) (f g : File a seed) (key : addr a seed p f = addr a seed p g)
    (st : fileStatement a seed f = fileStatement a seed g) (H G : Oracle)
    (outside : ∀ tr n, tr ≠ addr a seed p f → H tr n = G tr n) :
    let c := ch a seed H f
    let d := ch a seed G g
    c.βlo = d.βlo ∧ c.ρ = d.ρ ∧ c.lam = d.lam ∧ (p = .alpha → c.σ = d.σ ∧ c.δ = d.δ) := by
  intro c d
  obtain ⟨vk,y1,y0⟩ := compatible a seed p f g key
  obtain ⟨rk,v1,v0⟩ := CheckpointValueAddress.compatible a seed f g vk
  obtain ⟨_,ms⟩ := CheckpointRound.compatible a seed f g 24 rk
  have full (z : File a seed) : z.proof.roundBytes.take ((24 : Fin 25).val + 1) = z.proof.roundBytes := List.take_of_length_le (by simp [StackProof.roundBytes])
  rw [full,full] at ms
  have vb : f.proof.valueBytes = g.proof.valueBytes := by simp [StackProof.valueBytes,v1,v0]
  have cb : f.proof.claimBytes = g.proof.claimBytes := by simp [StackProof.claimBytes,y1,y0]
  have last : (addr a seed p f).getLast? = some (squeeze (Point.label p) kindC 1) := by cases p <;> simp [addr,Point.label]
  have early (tr : Transcript) (s : String) (sk : UInt8) (k n : ℕ) (ne : labelBytes s ≠ labelBytes (Point.label p)) :
      tr.squeeze H s sk k n = tr.squeeze G s sk k n := by
    apply Prod.ext
    swap
    · rfl
    apply outside
    intro clash
    exact ne (congrArg Op.label (Option.some.inj ((by simp : (tr ++ [squeeze s sk k]).getLast? = some (squeeze s sk k)).symm.trans ((congrArg List.getLast? clash).trans last))))
  have rounds (tr : Transcript) (xs : List (List UInt8)) : scRounds (q := Params.v1Modulus) (r := 2) H "sum/round" "sum/r" tr xs =
      scRounds G "sum/round" "sum/r" tr xs := by
    induction xs generalizing tr with
    | nil => rfl
    | cons h t ih => simp only [scRounds,early _ "sum/r" _ _ _ (by cases p <;> decide +kernel),ih]
  have first : c.βlo = d.βlo ∧ c.ρ = d.ρ ∧ c.lam = d.lam := by
    simp only [c,d,ch,laneChallenges,LaneReplyFork.withOracle_reads,st,ms,vb,rounds,
      early _ "sum/alpha" _ _ _ (by cases p <;> decide +kernel),early _ "sum/beta" _ _ _ (by cases p <;> decide +kernel),
      early _ "sum/gamma" _ _ _ (by cases p <;> decide +kernel),early _ "sum/lambda" _ _ _ (by cases p <;> decide +kernel)]
    exact ⟨rfl,rfl,rfl⟩
  refine ⟨first.1,first.2.1,first.2.2,?_⟩
  rintro rfl
  simp only [c,d,ch,laneChallenges,LaneReplyFork.withOracle_reads,st,ms,vb,cb,rounds,
    early _ "sum/alpha" _ _ _ (by decide +kernel),early _ "sum/beta" _ _ _ (by decide +kernel),
    early _ "sum/gamma" _ _ _ (by decide +kernel),early _ "sum/lambda" _ _ _ (by decide +kernel),
    early _ "fold/sigma" _ _ _ (by decide +kernel),early _ "fold/delta" _ _ _ (by decide +kernel)]
  exact ⟨rfl,rfl⟩

open CheckpointNestedPair
open CheckpointReportFork (validation)
noncomputable def coefficients (p : Point) (H : Oracle) (f : File a seed) (uv : CheckpointTrueRound.Witness × CheckpointTrueRound.Witness)
    (b : Bool) : CheckpointRingFork.R × CheckpointRingFork.R :=
  let c := ch a seed H f
  let row := witnessRow a seed H f (if b then uv.2 else uv.1) b
  match p with
  | .sigma => (row 0,row 1)
  | .alpha => (row 0+c.σ.toRq*row 1,c.δ.toRq*row 1 - if b then 0 else (f.proof.F 0).toRq)

theorem coefficients_eq (p : Point) (H G : Oracle) (f g : File a seed) (key : addr a seed p f = addr a seed p g)
    (st : fileStatement a seed f = fileStatement a seed g) (outside : ∀ tr n, tr ≠ addr a seed p f → H tr n = G tr n)
    (uv : CheckpointTrueRound.Witness × CheckpointTrueRound.Witness) (b : Bool) :
    coefficients a seed p H f uv b = coefficients a seed p G g uv b := by
  obtain ⟨_,y1,y0⟩ := compatible a seed p f g key
  obtain ⟨beta,rho,lam,next⟩ := before a seed p f g key st H G outside
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  cases p with
  | sigma => simp only [coefficients,witnessRow,beta,rho,lam,run,y1,y0]
  | alpha =>
    obtain ⟨sig,delta⟩ := next rfl
    simp only [coefficients,witnessRow,beta,rho,lam,run,y1,y0,sig,delta,(alpha_prefix a seed f g key).2]

open CheckpointFinalEntry (Words)
def live (z : CheckpointRingFork.R × CheckpointRingFork.R) := z.1 ≠ 0 ∨ z.2 ≠ 0
open Classical in
noncomputable def chosen (v : Bool → CheckpointRingFork.R × CheckpointRingFork.R) : CheckpointRingFork.R × CheckpointRingFork.R :=
  if live (v true) then v true else v false

theorem chosen_root (v : Bool → CheckpointRingFork.R × CheckpointRingFork.R) (x : CheckpointRingFork.R)
    (nonempty : ∃ b, live (v b)) (eq : ∀ b, (v b).1+x*(v b).2 = 0) : Root (chosen v) x := by
  unfold chosen
  split
  · rename_i ne; exact ⟨ne,eq true⟩
  · rename_i no
    obtain ⟨b,h⟩ := nonempty
    cases b with
    | true => exact (no h).elim
    | false => exact ⟨h,eq false⟩

noncomputable def draw (pt : Point) (H : Oracle) (f : File a seed) : CheckpointRingFork.R :=
  match pt with | .sigma => (ch a seed H f).σ.toRq | .alpha => (ch a seed H f).αF.toRq

noncomputable def pickedCoeffs (pt : Point) (H : Oracle) (p : Pair a seed) :=
  chosen (coefficients a seed pt H p.1.1 (witnesses a seed H p))

def Vanishes (pt : Point) (H : Oracle) (p : Pair a seed) := Root (pickedCoeffs a seed pt H p) (draw a seed pt H p.1.1)

theorem dichotomy (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (bad : NonzeroRow a seed H p) :
    CheckpointTerminalRows.DigestCollision a seed p.1.1 p.2.2.1 ∨ Vanishes a seed .sigma H p ∨ Vanishes a seed .alpha H p := by
  rcases CheckpointFoldResidual.identities a seed H A n xs p got with collision | eq
  · exact Or.inl collision
  right
  let co := fun pt => coefficients a seed pt H p.1.1 (witnesses a seed H p)
  by_cases nonempty : ∃ b, live (co .alpha b)
  · right
    exact chosen_root _ _ nonempty eq
  left
  apply chosen_root (co .sigma)
  · obtain ⟨b,i,h⟩ := bad
    use b
    fin_cases i
    · exact Or.inl h
    · exact Or.inr h
  · intro b
    by_contra h
    exact nonempty ⟨b,Or.inl h⟩

variable (pt : Point) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n) (m : ℕ) (ys : Retry.Tape Words m)
noncomputable abbrev program := CheckpointForkStage.fork a seed Prod.fst (reports a seed A n xs) (stage a seed pt) m ys
noncomputable abbrev replace := CheckpointForkStage.replace a seed (stage a seed pt)
noncomputable def comparison (Z : Oracle) (k : Key a seed pt) :=
  let out := CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (stage a seed pt) Z k.val m ys
  match out.1 with
  | none => (0,0)
  | some (y,r) => chosen (coefficients a seed pt Z r.1.1 (witnesses a seed (replace a seed pt Z k.val y) r))

theorem detect (base : Oracle) (t : Table a seed pt) (p r : Pair a seed) (y : Words)
    (hit : (evalWithAnswerFn (answer (field a seed pt base t)) (program a seed pt A n xs m ys)).1 = some (p,y,r))
    (bad : Vanishes a seed pt (field a seed pt base t) p) :
    let H := field a seed pt base t
    Break a seed H (replace a seed pt H (addr a seed pt p.1.1) y) p r ∨
      Returned a seed pt A base (comparison a seed pt A n xs m ys) t := by
  intro H
  let k0 := addr a seed pt p.1.1
  let G := replace a seed pt H k0 y
  obtain ⟨orig,alt,key,_⟩ := CheckpointForkStage.retained a seed Prod.fst (reports a seed A n xs) (stage a seed pt) H m ys p r y hit
  change addr a seed pt r.1.1 = k0 at key
  have original := ((validation a seed _ _ _ _).mp orig).1
  have alternate := ((validation a seed _ _ _ _).mp alt).1
  have returned := CheckpointNestedPair.original_return a seed A n xs H p original
  let k : Key a seed pt := ⟨k0,covers a seed pt H A p.1 returned⟩
  let Z := mask a seed pt H k
  have vk := (compatible a seed pt r.1.1 p.1.1 key).1
  have rk := (CheckpointValueAddress.compatible a seed r.1.1 p.1.1 vk).1
  rcases agreement a seed A n xs 24 H G p r original alternate rk with br | ⟨st,ws⟩
  · exact Or.inl br
  right
  refine ⟨p.1,returned,k,rfl,?_⟩
  have blind := (CheckpointBlindRetry.Stage.retained a seed Prod.fst (reports a seed A n xs) (stage a seed pt) 0 H m ys p r y hit).1
  change (CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (stage a seed pt) Z k.val m ys).1 = some (y,r) at blind
  have cancel : replace a seed pt Z k.val y = G := by
    funext tr i
    by_cases h : tr = k.val <;> simp [replace,Z,mask,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,G,k,h,k0]
  have eq := coefficients_eq a seed pt H Z p.1.1 r.1.1 key.symm st
    (fun tr i ne => by simp [Z,mask,CheckpointEntryRetry.replaceEntry,k,k0,ne]) (witnesses a seed H p)
  have same : comparison a seed pt A n xs m ys Z k = pickedCoeffs a seed pt H p := by
    simp only [comparison,blind,cancel,ws,pickedCoeffs]
    exact congrArg chosen (funext fun b => (eq b).symm)
  rw [same]
  cases pt <;> exact bad

end ProtogaLattice.Exec.IVC.CheckpointRingCausal
