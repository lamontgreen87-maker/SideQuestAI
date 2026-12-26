import Mathlib

open EuclideanGeometry

-- domain: euclidean_geometry | title: 2D Coordinate Cauchy-Schwarz Inequality | diff: 3
theorem geom7_coord2d_cauchy_schwarz (x y : EuclideanSpace ℝ (Fin 2)) :
    (x 0 * y 0 + x 1 * y 1) ^ 2 ≤ ‖x‖ ^ 2 * ‖y‖ ^ 2 := by sorry

-- domain: euclidean_geometry | title: 2D Coordinate Dot-Product Polarization Identity | diff: 3
theorem geom7_coord2d_polarization (x y : EuclideanSpace ℝ (Fin 2)) :
    ‖x + y‖ ^ 2 - ‖x - y‖ ^ 2 = 4 * (x 0 * y 0 + x 1 * y 1) := by sorry

-- domain: euclidean_geometry | title: Weak Betweenness Distance Additivity | diff: 3
theorem geom7_wbtw_dist_add {E P : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [MetricSpace P] [NormedAddTorsor E P] {x y z : P} (h : Wbtw ℝ x y z) :
    dist x y + dist y z = dist x z := by sorry

-- domain: euclidean_geometry | title: Affine Midpoint Weak Betweenness | diff: 3
theorem geom7_wbtw_midpoint {V P : Type*} [AddCommGroup V] [Module ℝ V] [AddTorsor V P]
    (x y : P) :
    Wbtw ℝ x (midpoint ℝ x y) y := by sorry

-- domain: euclidean_geometry | title: Convex Segment Membership Distance Sum | diff: 4
theorem geom7_segment_dist_add {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {x y z : E} (h : y ∈ segment ℝ x z) :
    dist x y + dist y z = dist x z := by sorry

-- domain: euclidean_geometry | title: Affine Orthogonal Projection Containment | diff: 4
theorem geom7_orthogonal_projection_mem {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    (s : AffineSubspace ℝ P) [Nonempty s] [s.direction.HasOrthogonalProjection] (p : P) :
    ↑(orthogonalProjection s p) ∈ s := by sorry

-- domain: euclidean_geometry | title: Euclidean Stewart's Cevian Identity | diff: 4
theorem geom7_euclid_stewart {V P : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    [MetricSpace P] [NormedAddTorsor V P] (a b c p : P) (h : ∠ b p c = Real.pi) :
    dist a b ^ 2 * dist c p + dist a c ^ 2 * dist b p =
      dist b c * (dist a p ^ 2 + dist b p * dist c p) := by sorry

-- domain: euclidean_geometry | title: Circle Inversion Is an Involution | diff: 4
theorem geom7_inversion_involutive {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    (c : P) {R : ℝ} (hR : R ≠ 0) (x : P) :
    EuclideanGeometry.inversion c R (EuclideanGeometry.inversion c R x) = x := by sorry

-- domain: euclidean_geometry | title: Circle Inversion Fixes Points on the Circle | diff: 4
theorem geom7_inversion_on_sphere {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {c x : P} {R : ℝ} (h : x ∈ Metric.sphere c R) :
    EuclideanGeometry.inversion c R x = x := by sorry

-- domain: euclidean_geometry | title: Circle Inversion Radial Distance Formula | diff: 4
theorem geom7_inversion_dist_center {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    (c x : P) (R : ℝ) :
    dist (EuclideanGeometry.inversion c R x) c = R ^ 2 / dist x c := by sorry

-- domain: euclidean_geometry | title: Circle Inversion Cross-Distance Scaling Law | diff: 5
theorem geom7_inversion_dist_inversion {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {c x y : P} (hx : x ≠ c) (hy : y ≠ c) (R : ℝ) :
    dist (EuclideanGeometry.inversion c R x) (EuclideanGeometry.inversion c R y) =
      R ^ 2 / (dist x c * dist y c) * dist x y := by sorry

-- domain: euclidean_geometry | title: Sphere Tangent Radius Perpendicularity | diff: 4
theorem geom7_tangent_inner_zero {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {s : EuclideanGeometry.Sphere P} {p x : P} {as : AffineSubspace ℝ P}
    (h : s.IsTangentAt p as) (hx : x ∈ as) :
    inner ℝ (x -ᵥ p) (p -ᵥ s.center) = 0 := by sorry

-- domain: euclidean_geometry | title: Sphere Tangent Right-Triangle Power Identity | diff: 4
theorem geom7_tangent_dist_sq {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {s : EuclideanGeometry.Sphere P} {p q : P} {as : AffineSubspace ℝ P}
    (h : s.IsTangentAt p as) (hq : q ∈ as) :
    dist q s.center ^ 2 = s.radius ^ 2 + dist q p ^ 2 := by sorry

-- domain: euclidean_geometry | title: Equal Tangent Segments from an External Point | diff: 4
theorem geom7_tangent_segments_equal {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {s : EuclideanGeometry.Sphere P} {p₁ p₂ q : P} {as₁ as₂ : AffineSubspace ℝ P}
    (h₁ : s.IsTangentAt p₁ as₁) (h₂ : s.IsTangentAt p₂ as₂) (hq₁ : q ∈ as₁) (hq₂ : q ∈ as₂) :
    dist q p₁ = dist q p₂ := by sorry

-- domain: euclidean_geometry | title: Euclidean SSS Triangle Congruence | diff: 4
theorem geom7_triangle_sss_congruence {V₁ V₂ P₁ P₂ : Type*}
    [NormedAddCommGroup V₁] [NormedAddCommGroup V₂]
    [InnerProductSpace ℝ V₁] [InnerProductSpace ℝ V₂]
    [MetricSpace P₁] [MetricSpace P₂]
    [NormedAddTorsor V₁ P₁] [NormedAddTorsor V₂ P₂]
    {a b c : P₁} {a' b' c' : P₂}
    (hd₁ : dist a b = dist a' b') (hd₂ : dist b c = dist b' c') (hd₃ : dist c a = dist c' a') :
    Congruent ![a, b, c] ![a', b', c'] := by sorry

-- domain: euclidean_geometry | title: Euclidean AA Triangle Similarity | diff: 4
theorem geom7_triangle_aa_similarity {V₁ V₂ P₁ P₂ : Type*}
    [NormedAddCommGroup V₁] [NormedAddCommGroup V₂]
    [InnerProductSpace ℝ V₁] [InnerProductSpace ℝ V₂]
    [MetricSpace P₁] [MetricSpace P₂]
    [NormedAddTorsor V₁ P₁] [NormedAddTorsor V₂ P₂]
    {a b c : P₁} {a' b' c' : P₂}
    (h_not_col : ¬ Collinear ℝ {a, b, c})
    (h₁ : ∠ a b c = ∠ a' b' c') (h₂ : ∠ b c a = ∠ b' c' a') :
    Similar ![a, b, c] ![a', b', c'] := by sorry

-- domain: euclidean_geometry | title: Simplex Circumcenter Equidistance | diff: 4
theorem geom7_circumcenter_equidistant {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {n : ℕ} (s : Affine.Simplex ℝ P n) (i : Fin (n + 1)) :
    dist (s.points i) s.circumcenter = s.circumradius := by sorry

-- domain: euclidean_geometry | title: Triangle Altitude Foot on Nine-Point Circle | diff: 5
theorem geom7_nine_point_altitude_foot {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    (s : Affine.Triangle ℝ P) (i : Fin 3) :
    s.altitudeFoot i ∈ s.ninePointCircle := by sorry

-- domain: euclidean_geometry | title: Euclidean Ptolemy's Inequality | diff: 5
theorem geom7_ptolemy_inequality {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    (a b c d : P) :
    dist a c * dist b d ≤ dist a b * dist c d + dist b c * dist a d := by sorry

-- domain: euclidean_geometry | title: Cyclic Quadrilateral Ptolemy's Theorem | diff: 5
theorem geom7_ptolemy_cospherical_eq {V P : Type*} [NormedAddCommGroup V]
    [InnerProductSpace ℝ V] [MetricSpace P] [NormedAddTorsor V P]
    {a b c d p : P} (h : Cospherical ({a, b, c, d} : Set P))
    (hapc : ∠ a p c = Real.pi) (hbpd : ∠ b p d = Real.pi) :
    dist a b * dist c d + dist b c * dist d a = dist a c * dist b d := by sorry

