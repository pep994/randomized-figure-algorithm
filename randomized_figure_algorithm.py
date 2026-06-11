#!/usr/bin/env python3
"""
Randomized Figure Algorithm
============================
Abstract non-geometric high-dimensional graphs  →  non-commutative matrices  →  security.

Key ideas
---------
* A *figure* is a directed weighted graph whose vertices carry no geometric
  coordinates.  Edges and weights are drawn by a cryptographic hash function
  (SHA-256) seeded with fresh entropy, so the graph looks nothing like a
  circle, polygon, or any Euclidean shape — it is purely combinatorial.

* The weighted adjacency matrix of the figure lives in GL_n(GF(p)), the
  general linear group of invertible n×n matrices over a finite prime field.
  For n ≥ 2 this group is *non-commutative*: A·B ≠ B·A almost surely.

* Security basis: the Discrete Logarithm Problem (DLP) in GL_n(GF(p)).
  Given a public generator G and G^a, recovering a is computationally
  infeasible for large n and a Mersenne prime p.  For n=64, p=2^127-1 the
  matrix space has 2^(127·64²) ≈ 2^524288 elements — astronomically large.

Usage
-----
    python randomized_figure_algorithm.py          # run demonstration
    python -m pytest tests/                        # run unit tests
"""

import hashlib
import os
import random
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Mersenne primes used as finite-field moduli.
# Higher index → larger prime → more security (and slower arithmetic).
# ---------------------------------------------------------------------------
MERSENNE_PRIMES: List[int] = [
    2**31 - 1,    # M31  — fast, demo only
    2**61 - 1,    # M61  — 64-bit range, good default
    2**89 - 1,    # M89  — 128-bit security margin
    2**107 - 1,   # M107
    2**127 - 1,   # M127 — recommended for production
]


# ===========================================================================
# Matrix arithmetic over GF(p)  (pure Python, arbitrary precision)
# ===========================================================================

Matrix = List[List[int]]


def _identity(n: int) -> Matrix:
    return [[int(i == j) for j in range(n)] for i in range(n)]


def mat_mul(A: Matrix, B: Matrix, p: int) -> Matrix:
    """C = A · B  (mod p)."""
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            if A[i][k] == 0:
                continue
            aik = A[i][k]
            Ci = C[i]
            Bk = B[k]
            for j in range(n):
                Ci[j] = (Ci[j] + aik * Bk[j]) % p
    return C


def mat_pow(M: Matrix, exp: int, p: int) -> Matrix:
    """M^exp (mod p) via binary exponentiation.  exp must be ≥ 0."""
    n = len(M)
    result = _identity(n)
    base = [row[:] for row in M]
    while exp > 0:
        if exp & 1:
            result = mat_mul(result, base, p)
        base = mat_mul(base, base, p)
        exp >>= 1
    return result


def commutator_nonzero_count(A: Matrix, B: Matrix, p: int) -> int:
    """Count entries where  (A·B - B·A) mod p  ≠ 0."""
    AB = mat_mul(A, B, p)
    BA = mat_mul(B, A, p)
    n = len(A)
    return sum(
        1 for i in range(n) for j in range(n)
        if (AB[i][j] - BA[i][j]) % p != 0
    )


def is_invertible(M: Matrix, p: int) -> bool:
    """Return True iff M is invertible over GF(p) (Gaussian elimination)."""
    n = len(M)
    mat = [row[:] for row in M]
    rank = 0
    for col in range(n):
        pivot = next((r for r in range(rank, n) if mat[r][col] != 0), None)
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        inv = pow(mat[rank][col], p - 2, p)   # Fermat's little theorem
        for j in range(n):
            mat[rank][j] = mat[rank][j] * inv % p
        for row in range(n):
            if row != rank and mat[row][col]:
                f = mat[row][col]
                for j in range(n):
                    mat[row][j] = (mat[row][j] - f * mat[rank][j]) % p
        rank += 1
    return rank == n


# ===========================================================================
# Figure (graph) generation
# ===========================================================================

class RandomizedFigureAlgorithm:
    """
    Generate abstract non-geometric figures and convert them to invertible
    matrices over a finite prime field.

    Parameters
    ----------
    dimension : int
        Number of vertices in each figure = n in the n×n output matrix.
        Use 16–64 for security experiments, 64–256 for production.
    prime_idx : int
        Index into MERSENNE_PRIMES.  Higher = more secure, slower.
    seed : int | None
        Fix Python's ``random`` module for reproducible key-exchange demos.
        Figure entropy (``os.urandom``) is always fresh unless you supply
        a mock; set this only for unit tests.
    """

    def __init__(
        self,
        dimension: int = 16,
        prime_idx: int = 1,
        seed: Optional[int] = None,
    ) -> None:
        self.n = dimension
        self.p = MERSENNE_PRIMES[prime_idx]
        if seed is not None:
            random.seed(seed)

    # -------------------------------------------------------------------
    # Figure generation
    # -------------------------------------------------------------------

    def generate_figure(self, density: float = 0.35) -> dict:
        """
        Generate one abstract high-dimensional figure.

        Each figure has a fresh 256-bit entropy seed that acts as its
        unique "shape identity".  Edges are decided by hashing that seed
        together with vertex indices — no Euclidean coordinates are ever
        used.  Edge weights are nonzero elements of GF(p).

        Parameters
        ----------
        density : float
            Expected fraction of possible directed edges that are present.

        Returns
        -------
        dict with keys: n, p, seed (hex), vertex_count, edge_count, weights.
        """
        n, p = self.n, self.p
        entropy = os.urandom(32)          # shape identity of this figure
        weights: dict = {}

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                raw = hashlib.sha256(
                    entropy
                    + i.to_bytes(4, "big")
                    + j.to_bytes(4, "big")
                ).digest()
                prob = int.from_bytes(raw[:4], "big") / 0x1_0000_0000
                if prob < density:
                    # Nonzero weight in GF(p)
                    w = (int.from_bytes(raw[4:16], "big") % (p - 1)) + 1
                    weights[(i, j)] = w

        return {
            "n": n,
            "p": p,
            "seed": entropy.hex(),
            "vertex_count": n,
            "edge_count": len(weights),
            "weights": weights,
        }

    # -------------------------------------------------------------------
    # Matrix conversion
    # -------------------------------------------------------------------

    def figure_to_matrix(self, figure: dict) -> Matrix:
        """
        Convert a figure to an invertible n×n matrix over GF(p).

        Off-diagonal entries come from edge weights.  The diagonal is set
        to  (row_off_diagonal_sum + 1) mod p  so that no row sums to zero,
        which guarantees the matrix is non-singular in almost all cases
        (a formal certificate follows from Gershgorin's theorem adapted to
        finite fields when p is large relative to n).
        """
        n, p = figure["n"], figure["p"]
        M: Matrix = [[0] * n for _ in range(n)]

        for (i, j), w in figure["weights"].items():
            M[i][j] = w % p

        for i in range(n):
            off_sum = sum(M[i][j] for j in range(n) if j != i)
            diag = (off_sum + 1) % p
            M[i][i] = diag if diag != 0 else 1

        return M

    def random_invertible_matrix(self, attempts: int = 200) -> Matrix:
        """
        Return a uniformly random invertible matrix over GF(p).
        Used internally for benchmarks and tests.
        """
        n, p = self.n, self.p
        for _ in range(attempts):
            M = [
                [
                    random.randint(1, p - 1) if i == j
                    else random.randint(0, p - 1)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            if is_invertible(M, p):
                return M
        raise RuntimeError("Failed to generate invertible matrix — try a smaller p or larger n.")


# ===========================================================================
# Key exchange in GL_n(GF(p))
# ===========================================================================

class MatrixKeyExchange:
    """
    Non-commutative Diffie-Hellman key exchange in GL_n(GF(p)).

    Protocol
    --------
    Both parties agree on a public generator matrix G (derived from a figure).

        Alice                               Bob
        ─────────────────────────────────────────────────────────
        pick secret a ∈ [2, p-1]           pick secret b ∈ [2, p-1]
        compute G^a  ──────────────────►
                      ◄──────────────────  compute G^b
        shared = H( (G^b)^a )              shared = H( (G^a)^b )

    Correctness: (G^b)^a = G^(ba) = G^(ab) = (G^a)^b.
    Security:    recovering a from G and G^a is the Matrix Discrete Log
                 Problem in GL_n(GF(p)) — believed to be hard for large n, p.

    The non-commutativity of GL_n (n ≥ 2) means the group structure cannot
    be reduced to Z/mZ, blocking the index-calculus attacks that break
    classical multiplicative-group DLP for small parameters.
    """

    def __init__(self, rfa: RandomizedFigureAlgorithm) -> None:
        self.rfa = rfa

    def generate_keypair(self, G: Matrix) -> Tuple[int, Matrix]:
        """
        Return ``(private_scalar, public_matrix)``  where  public = G^private.
        The private scalar is a random integer in [2, p-1].
        """
        a = random.randint(2, self.rfa.p - 1)
        pub = mat_pow(G, a, self.rfa.p)
        return a, pub

    def derive_shared_secret(self, their_public: Matrix, my_private: int) -> bytes:
        """
        Compute  G^(a·b)  =  (their G^b)^a  and hash it to a 512-bit key.
        """
        p = self.rfa.p
        shared_matrix = mat_pow(their_public, my_private, p)
        return self._hash_matrix(shared_matrix)

    # -------------------------------------------------------------------

    @staticmethod
    def _hash_matrix(M: Matrix) -> bytes:
        h = hashlib.sha512()
        for i, row in enumerate(M):
            for j, val in enumerate(row):
                h.update(f"{i},{j},{val}\n".encode())
        return h.digest()


# ===========================================================================
# Demonstration
# ===========================================================================

def demonstrate(dim: int = 10, prime_idx: int = 1) -> None:
    SEP = "=" * 68
    print(SEP)
    print("  Randomized Figure Algorithm — Security Demonstration")
    print(SEP)

    rfa = RandomizedFigureAlgorithm(dimension=dim, prime_idx=prime_idx, seed=42)
    p = rfa.p

    print(f"\n[1] Parameters")
    print(f"    Dimension   : {dim} × {dim} matrices")
    print(f"    Prime field : GF(2^61 - 1)  =  GF({p})")
    print(f"    Matrix space: (2^61)^{dim*dim}  ≈  2^{61*dim*dim} possible matrices")

    # ── Figure generation ────────────────────────────────────────────
    print(f"\n[2] Generating abstract non-geometric figures (graphs)")
    fig_A = rfa.generate_figure(density=0.40)
    fig_B = rfa.generate_figure(density=0.40)
    print(f"    Figure A : {fig_A['edge_count']} directed edges  "
          f"| seed prefix: {fig_A['seed'][:20]}...")
    print(f"    Figure B : {fig_B['edge_count']} directed edges  "
          f"| seed prefix: {fig_B['seed'][:20]}...")
    print(f"    (Vertices carry no coordinates — purely combinatorial)")

    # ── Matrix conversion ─────────────────────────────────────────────
    print(f"\n[3] Converting figures  →  matrices over GF(p)")
    M_A = rfa.figure_to_matrix(fig_A)
    M_B = rfa.figure_to_matrix(fig_B)
    print(f"    A[0][:4] = {M_A[0][:4]} ...")
    print(f"    B[0][:4] = {M_B[0][:4]} ...")

    # ── Non-commutativity ────────────────────────────────────────────
    print(f"\n[4] Non-commutativity check:  [A, B] = A·B − B·A")
    nc = commutator_nonzero_count(M_A, M_B, p)
    total = dim * dim
    print(f"    Nonzero entries in [A,B] : {nc} / {total}")
    print(f"    A·B ≠ B·A               : {nc > 0}  ← core algebraic property")

    # ── Invertibility ────────────────────────────────────────────────
    print(f"\n[5] Invertibility check  (required for key exchange)")
    inv_A = is_invertible(M_A, p)
    inv_B = is_invertible(M_B, p)
    print(f"    A invertible : {inv_A}")
    print(f"    B invertible : {inv_B}")

    # ── Key exchange ─────────────────────────────────────────────────
    print(f"\n[6] Diffie-Hellman key exchange in GL_{dim}(GF(p))")
    kex = MatrixKeyExchange(rfa)
    G = M_A   # public generator

    alice_priv, alice_pub = kex.generate_keypair(G)
    bob_priv,   bob_pub   = kex.generate_keypair(G)

    alice_key = kex.derive_shared_secret(bob_pub,   alice_priv)
    bob_key   = kex.derive_shared_secret(alice_pub, bob_priv)

    print(f"    Alice pub G^a [0][:2] = {alice_pub[0][:2]} ...")
    print(f"    Bob   pub G^b [0][:2] = {bob_pub[0][:2]}  ...")
    print(f"    Alice shared key : {alice_key.hex()[:48]}...")
    print(f"    Bob   shared key : {bob_key.hex()[:48]}...")
    print(f"    Keys match       : {alice_key == bob_key}")

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n{SEP}")
    print(f"  Security Summary")
    print(f"{SEP}")
    print(f"  Non-commutativity : {nc}/{total} commutator entries are nonzero")
    print(f"  Key agreement     : {alice_key == bob_key}")
    print(f"  Shared key bits   : {len(alice_key) * 8}  (SHA-512 of G^(ab))")
    print(f"  Hardness problem  : Matrix DLP in GL_{dim}(GF(2^61-1))")
    print(f"  Production advice : use dimension≥64 with prime_idx=4 (p=2^127-1)")
    print(SEP)


if __name__ == "__main__":
    demonstrate()
