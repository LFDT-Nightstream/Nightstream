import ProtogaLattice.Proofs.Compression.Fresh.Direct.AccRegisterBatch
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# The batches of the register with cube members

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 2. The batch
of a register (`Register.batch`) and of a register with a first table (`AccRegister.batch`)
have three members with a seventh power: the two kinds' shared lanes and the lane of rows. Here
each batch is extended by three cube members, one for each, and those members' rows are
replaced by rows of degree 3.

* `Register.cubes`, `AccRegister.cubes`: **the extensions.**
* `Register.cubes_degree`, `AccRegister.cubes_degree`: every row of the extended batch has
  degree at most 3, for CCSs whose terms with cubes have at most 3 factors.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.DirectFresh.SharedLane ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q] [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q)

omit [NeZero q] in
/-- **A shared lane's row with cubes agrees with the lane's row** as member `j` of a batch,
where the cube's column holds the cube of the member's value `3`. -/
theorem cubedPoly_agrees {members extra : ℕ} (Ck : FqCCS q (2 ^ n) M 4) (j : Fin members)
    (y : Fin (members + extra) × Option (Fin 4))
    (v : Fin (members + extra) × Option (Fin 4) → E)
    (cube : v y = v (Fin.castAdd extra j, some 3) ^ 3) :
    eval v (cubedPoly (E := E) Ck 3 (fun l => (Fin.castAdd extra j, some l)) y) =
      eval (fun p => v (Fin.castAdd extra p.1, p.2)) (poly (E := E) Ck j) := by
  rw [eval_cubedPoly Ck 3 _ y v cube, poly, eval_rename]
  rfl

/-- **The row of rows with a cube agrees with the lane's row** as member `j` of a batch. -/
theorem cubedRowGate_agrees {members extra : ℕ} (j : Fin members)
    (y : Fin (members + extra) × Option (Fin 4))
    (v : Fin (members + extra) × Option (Fin 4) → E)
    (cube : v y = v (Fin.castAdd extra j, some 3) ^ 3) :
    eval v (cubedRowGate (E := E) (fun e => (Fin.castAdd extra j, some e)) y) =
      eval (fun p => v (Fin.castAdd extra p.1, p.2)) (rowGateAt (E := E) j id) := by
  rw [eval_cubedRowGate _ y v cube, rowGateAt, eval_rename, eval_rowGate]
  rfl

namespace Register

variable (index : ℕ) (clear : Prop) [Decidable clear]

/-- The rows with cubes of the register's three members, in the columns of the batch extended
by three members. -/
noncomputable def cubedRows : Fin 3 → MvPolynomial (Fin (3 + 3) × Option (Fin 4)) E :=
  ![cubedPoly (C .light) 3 (fun l => (Fin.castAdd 3 (0 : Fin 3), some l))
      (Fin.natAdd 3 (0 : Fin 3), some 0),
    cubedPoly (C .refresh) 3 (fun l => (Fin.castAdd 3 (1 : Fin 3), some l))
      (Fin.natAdd 3 (1 : Fin 3), some 0),
    cubedRowGate (fun e => (Fin.castAdd 3 (2 : Fin 3), some e)) (Fin.natAdd 3 (2 : Fin 3), some 0)]

/-- **The register's batch with three cube members**: cube `t` holds, in the value `0` of its
lane, the cube of the value `3` of member `t`. -/
noncomputable def cubes : Extension (batch (E := E) C count read L index clear) 3 :=
  Extension.ofCubes _ (id : Fin 3 → Fin 3) 0 3 (cubedRows C) fun j v held => by
    change Fin 3 at j
    fin_cases j
    · exact cubedPoly_agrees (C .light) (0 : Fin 3) _ v (held (0 : Fin 3))
    · exact cubedPoly_agrees (C .refresh) (1 : Fin 3) _ v (held (1 : Fin 3))
    · exact cubedRowGate_agrees (2 : Fin 3) _ v (held (2 : Fin 3))

omit [NeZero q] in
theorem cubedRows_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) (j : Fin 3) :
    (cubedRows (E := E) C j).totalDegree ≤ 3 := by
  fin_cases j
  · exact (cubedPoly_degree (C .light) 3 _ _).trans (short .light)
  · exact (cubedPoly_degree (C .refresh) 3 _ _).trans (short .refresh)
  · exact cubedRowGate_degree (E := E) (fun e => (Fin.castAdd 3 (2 : Fin 3), some e))
      (Fin.natAdd 3 (2 : Fin 3), some (0 : Fin 4))

theorem lane_degree (clear : Prop) [Decidable clear] (j : Fin 3) :
    ((![0, 0, if clear then 0 else 1] :
      Fin 3 → MvPolynomial (Fin 3 × Option (Fin 4)) E) j).totalDegree ≤ 3 := by
  fin_cases j
  · simp
  · simp
  · change (if clear then (0 : MvPolynomial _ E) else 1).totalDegree ≤ 3
    split_ifs <;> simp

/-- **Every row of the extended batch has degree at most 3.** -/
theorem cubes_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) :
    (∀ j, ((batch (E := E) C count read L index clear).lane j).totalDegree ≤ 3) ∧
      (∀ j, ((cubes (E := E) C count read L index clear).ccs j).totalDegree ≤ 3) ∧
      (∀ t, ((cubes (E := E) C count read L index clear).lane t).totalDegree ≤ 3) ∧
      ∀ t, ((cubes (E := E) C count read L index clear).rows t).totalDegree ≤ 3 :=
  ⟨lane_degree clear, cubedRows_degree C short,
    fun _ => (totalDegree_zero (R := E)).trans_le (Nat.zero_le 3), fun _ => cubeRow_degree _ _⟩

/-- **A cube member's rows vanish at a row where its cell holds the cube** of value `3` of its
member. -/
theorem cubes_held (d w : ℕ) (W : ℕ → E) (A : Fin 3 → Fin 4 → ℕ → ℕ → E)
    (Y : Fin 3 → Fin 4 → ℕ → ℕ → E) (t : Fin 3) (i : ℕ)
    (cube : (cubeSum w fun z => W z * Y t 0 i z) =
      (batch (E := E) C count read L index clear).columns w W A (t, some 3) i ^ 3) :
    ((cubes (E := E) C count read L index clear).extended d).residual
          (((cubes (E := E) C count read L index clear).extended d).lane (Fin.natAdd 3 t))
          (((cubes (E := E) C count read L index clear).extended d).columns w W
            ((cubes (E := E) C count read L index clear).weights A Y)) i = 0 ∧
      ((cubes (E := E) C count read L index clear).extended d).residual
          (((cubes (E := E) C count read L index clear).extended d).ccs (Fin.natAdd 3 t))
          (((cubes (E := E) C count read L index clear).extended d).columns w W
            ((cubes (E := E) C count read L index clear).weights A Y)) i = 0 :=
  Extension.ofCubes_held _ _ _ _ _ _ d w W A Y t i cube

end Register

namespace AccRegister

variable (Z : Fin 4 → ℕ → ℕ → E) (index : ℕ) (clear : Prop) [Decidable clear]

/-- The rows with cubes of the four members of the register with a first table, in the columns
of the batch extended by three members. The member of linear claims keeps its row. -/
noncomputable def cubedRows : Fin 4 → MvPolynomial (Fin (4 + 3) × Option (Fin 4)) E :=
  ![cubedPoly (C .light) 3 (fun l => (Fin.castAdd 3 (0 : Fin 4), some l))
      (Fin.natAdd 4 (0 : Fin 3), some 0),
    cubedPoly (C .refresh) 3 (fun l => (Fin.castAdd 3 (1 : Fin 4), some l))
      (Fin.natAdd 4 (1 : Fin 3), some 0),
    cubedRowGate (fun e => (Fin.castAdd 3 (2 : Fin 4), some e)) (Fin.natAdd 4 (2 : Fin 3), some 0),
    X (Fin.castAdd 3 (3 : Fin 4), some 1)]

/-- **The batch of the register with a first table, with three cube members**: cube `t` holds,
in the value `0` of its lane, the cube of the value `3` of member `t`. -/
noncomputable def cubes : Extension (batch (E := E) C count read L index clear) 3 :=
  Extension.ofCubes _ (Fin.castLE (by norm_num) : Fin 3 → Fin 4) 0 3 (cubedRows C)
    fun j v held => by
      change Fin 4 at j
      fin_cases j
      · exact cubedPoly_agrees (C .light) (0 : Fin 4) _ v (held (0 : Fin 3))
      · exact cubedPoly_agrees (C .refresh) (1 : Fin 4) _ v (held (1 : Fin 3))
      · exact cubedRowGate_agrees (2 : Fin 4) _ v (held (2 : Fin 3))
      · change eval v (X (Fin.castAdd 3 (3 : Fin 4), some (1 : Fin 4))) =
          eval (fun p : Fin 4 × Option (Fin 4) => v (Fin.castAdd 3 p.1, p.2))
            (X ((3 : Fin 4), some (1 : Fin 4)))
        rw [eval_X, eval_X]

omit [NeZero q] in
theorem cubedRows_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) (j : Fin 4) :
    (cubedRows (E := E) C j).totalDegree ≤ 3 := by
  fin_cases j
  · exact (cubedPoly_degree (C .light) 3 _ _).trans (short .light)
  · exact (cubedPoly_degree (C .refresh) 3 _ _).trans (short .refresh)
  · exact cubedRowGate_degree (E := E) (fun e => (Fin.castAdd 3 (2 : Fin 4), some e))
      (Fin.natAdd 4 (2 : Fin 3), some (0 : Fin 4))
  · change (X (Fin.castAdd 3 (3 : Fin 4), some (1 : Fin 4)) : MvPolynomial _ E).totalDegree ≤ 3
    rw [totalDegree_X]
    norm_num

theorem lane_degree (clear : Prop) [Decidable clear] (j : Fin 4) :
    ((![0, 0, if clear then 0 else 1, X ((3 : Fin 4), some (0 : Fin 4))] :
      Fin 4 → MvPolynomial (Fin 4 × Option (Fin 4)) E) j).totalDegree ≤ 3 := by
  fin_cases j
  · simp
  · simp
  · change (if clear then (0 : MvPolynomial _ E) else 1).totalDegree ≤ 3
    split_ifs <;> simp
  · change (X ((3 : Fin 4), some (0 : Fin 4)) : MvPolynomial _ E).totalDegree ≤ 3
    rw [totalDegree_X]
    norm_num

/-- **Every row of the extended batch has degree at most 3.** -/
theorem cubes_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) :
    (∀ j, ((batch (E := E) C count read L index clear).lane j).totalDegree ≤ 3) ∧
      (∀ j, ((cubes (E := E) C count read L index clear).ccs j).totalDegree ≤ 3) ∧
      (∀ t, ((cubes (E := E) C count read L index clear).lane t).totalDegree ≤ 3) ∧
      ∀ t, ((cubes (E := E) C count read L index clear).rows t).totalDegree ≤ 3 :=
  ⟨lane_degree clear, cubedRows_degree C short,
    fun _ => (totalDegree_zero (R := E)).trans_le (Nat.zero_le 3), fun _ => cubeRow_degree _ _⟩

/-- **A cube member's rows vanish at a row where its cell holds the cube** of value `3` of its
member. -/
theorem cubes_held (d w : ℕ) (W : ℕ → E) (A : Fin 8 → Fin 4 → ℕ → ℕ → E)
    (Y : Fin 3 → Fin 4 → ℕ → ℕ → E) (t : Fin 3) (i : ℕ)
    (cube : (cubeSum w fun z => W z * Y t 0 i z) =
      (batch (E := E) C count read L index clear).columns w W A ((Fin.castLE (by norm_num) t : Fin 4), some 3) i ^ 3) :
    ((cubes (E := E) C count read L index clear).extended d).residual
          (((cubes (E := E) C count read L index clear).extended d).lane (Fin.natAdd 4 t))
          (((cubes (E := E) C count read L index clear).extended d).columns w W
            ((cubes (E := E) C count read L index clear).weights A Y)) i = 0 ∧
      ((cubes (E := E) C count read L index clear).extended d).residual
          (((cubes (E := E) C count read L index clear).extended d).ccs (Fin.natAdd 4 t))
          (((cubes (E := E) C count read L index clear).extended d).columns w W
            ((cubes (E := E) C count read L index clear).weights A Y)) i = 0 :=
  Extension.ofCubes_held _ _ _ _ _ _ d w W A Y t i cube

end AccRegister

end ProtogaLattice.Exec.IVC.DirectFresh
