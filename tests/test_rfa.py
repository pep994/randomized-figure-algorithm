"""
Unit tests for the Randomized Figure Algorithm.
"""

import pytest
from randomized_figure_algorithm import (
    RandomizedFigureAlgorithm,
    MatrixKeyExchange,
    mat_mul,
    mat_pow,
    commutator_nonzero_count,
    is_invertible,
    _identity,
    MERSENNE_PRIMES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def rfa_small():
    """Tiny dimension for fast tests."""
    return RandomizedFigureAlgorithm(dimension=6, prime_idx=0, seed=0)


@pytest.fixture()
def rfa_medium():
    """Moderate dimension with M61."""
    return RandomizedFigureAlgorithm(dimension=8, prime_idx=1, seed=1)


# ---------------------------------------------------------------------------
# Matrix arithmetic
# ---------------------------------------------------------------------------

class TestMatrixArithmetic:
    def test_identity_mul(self, rfa_small):
        p = rfa_small.p
        n = rfa_small.n
        I = _identity(n)
        M = rfa_small.random_invertible_matrix()
        assert mat_mul(I, M, p) == M
        assert mat_mul(M, I, p) == M

    def test_mat_pow_zero(self, rfa_small):
        p = rfa_small.p
        n = rfa_small.n
        M = rfa_small.random_invertible_matrix()
        assert mat_pow(M, 0, p) == _identity(n)

    def test_mat_pow_one(self, rfa_small):
        p = rfa_small.p
        M = rfa_small.random_invertible_matrix()
        assert mat_pow(M, 1, p) == M

    def test_mat_pow_additive(self, rfa_small):
        """G^(a+b) == G^a · G^b."""
        p = rfa_small.p
        M = rfa_small.random_invertible_matrix()
        a, b = 7, 13
        Ga_b  = mat_pow(M, a + b, p)
        Ga_Gb = mat_mul(mat_pow(M, a, p), mat_pow(M, b, p), p)
        assert Ga_b == Ga_Gb

    def test_all_entries_in_field(self, rfa_small):
        p = rfa_small.p
        n = rfa_small.n
        M = rfa_small.random_invertible_matrix()
        A = mat_pow(M, 100, p)
        assert all(0 <= A[i][j] < p for i in range(n) for j in range(n))


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

class TestFigureGeneration:
    def test_figure_structure(self, rfa_small):
        fig = rfa_small.generate_figure(density=0.5)
        assert fig["n"] == rfa_small.n
        assert fig["p"] == rfa_small.p
        assert isinstance(fig["seed"], str) and len(fig["seed"]) == 64
        assert fig["edge_count"] == len(fig["weights"])

    def test_no_self_loops(self, rfa_small):
        fig = rfa_small.generate_figure(density=0.9)
        assert all(i != j for (i, j) in fig["weights"])

    def test_weights_in_field(self, rfa_small):
        fig = rfa_small.generate_figure(density=0.5)
        p = rfa_small.p
        assert all(1 <= w < p for w in fig["weights"].values())

    def test_different_seeds_differ(self, rfa_small):
        fig1 = rfa_small.generate_figure(density=0.5)
        fig2 = rfa_small.generate_figure(density=0.5)
        # Different entropy seeds → almost certainly different weight maps
        assert fig1["seed"] != fig2["seed"]

    def test_density_zero(self, rfa_small):
        fig = rfa_small.generate_figure(density=0.0)
        assert fig["edge_count"] == 0

    def test_density_full(self, rfa_small):
        fig = rfa_small.generate_figure(density=1.0)
        n = rfa_small.n
        assert fig["edge_count"] == n * (n - 1)   # all off-diagonal edges


# ---------------------------------------------------------------------------
# Matrix conversion
# ---------------------------------------------------------------------------

class TestFigureToMatrix:
    def test_shape(self, rfa_small):
        fig = rfa_small.generate_figure()
        M = rfa_small.figure_to_matrix(fig)
        n = rfa_small.n
        assert len(M) == n
        assert all(len(row) == n for row in M)

    def test_entries_in_field(self, rfa_small):
        fig = rfa_small.generate_figure()
        M = rfa_small.figure_to_matrix(fig)
        p = rfa_small.p
        assert all(0 <= M[i][j] < p
                   for i in range(rfa_small.n)
                   for j in range(rfa_small.n))

    def test_invertible(self, rfa_small):
        """Figure matrices should almost always be invertible."""
        p = rfa_small.p
        for _ in range(5):
            fig = rfa_small.generate_figure(density=0.4)
            M = rfa_small.figure_to_matrix(fig)
            assert is_invertible(M, p), "Figure matrix was not invertible"

    def test_diagonal_nonzero(self, rfa_small):
        fig = rfa_small.generate_figure(density=0.4)
        M = rfa_small.figure_to_matrix(fig)
        n = rfa_small.n
        assert all(M[i][i] != 0 for i in range(n))


# ---------------------------------------------------------------------------
# Non-commutativity
# ---------------------------------------------------------------------------

class TestNonCommutativity:
    def test_random_matrices_non_commutative(self, rfa_small):
        """Two independent random matrices almost surely don't commute."""
        p = rfa_small.p
        non_commuting_found = False
        for _ in range(10):
            A = rfa_small.random_invertible_matrix()
            B = rfa_small.random_invertible_matrix()
            if commutator_nonzero_count(A, B, p) > 0:
                non_commuting_found = True
                break
        assert non_commuting_found

    def test_figure_matrices_non_commutative(self, rfa_medium):
        """Figure-derived matrices should be non-commutative."""
        p = rfa_medium.p
        found = False
        for _ in range(5):
            A = rfa_medium.figure_to_matrix(rfa_medium.generate_figure())
            B = rfa_medium.figure_to_matrix(rfa_medium.generate_figure())
            if commutator_nonzero_count(A, B, p) > 0:
                found = True
                break
        assert found

    def test_matrix_does_commute_with_itself(self, rfa_small):
        p = rfa_small.p
        M = rfa_small.random_invertible_matrix()
        assert commutator_nonzero_count(M, M, p) == 0

    def test_matrix_commutes_with_identity(self, rfa_small):
        p = rfa_small.p
        n = rfa_small.n
        M = rfa_small.random_invertible_matrix()
        I = _identity(n)
        assert commutator_nonzero_count(M, I, p) == 0


# ---------------------------------------------------------------------------
# Key exchange
# ---------------------------------------------------------------------------

class TestKeyExchange:
    def test_shared_secret_matches(self, rfa_small):
        """Alice and Bob derive the same key from G^(ab) = G^(ba)."""
        kex = MatrixKeyExchange(rfa_small)
        fig = rfa_small.generate_figure(density=0.5)
        G = rfa_small.figure_to_matrix(fig)

        alice_priv, alice_pub = kex.generate_keypair(G)
        bob_priv,   bob_pub   = kex.generate_keypair(G)

        alice_key = kex.derive_shared_secret(bob_pub,   alice_priv)
        bob_key   = kex.derive_shared_secret(alice_pub, bob_priv)

        assert alice_key == bob_key

    def test_key_is_bytes(self, rfa_small):
        kex = MatrixKeyExchange(rfa_small)
        G = rfa_small.random_invertible_matrix()
        priv, pub = kex.generate_keypair(G)
        key = kex.derive_shared_secret(pub, priv)
        assert isinstance(key, bytes)
        assert len(key) == 64   # SHA-512

    def test_different_generators_different_keys(self, rfa_small):
        """Two independent runs with different generators yield different keys."""
        kex = MatrixKeyExchange(rfa_small)
        G1 = rfa_small.figure_to_matrix(rfa_small.generate_figure())
        G2 = rfa_small.figure_to_matrix(rfa_small.generate_figure())

        a1, pub_a1 = kex.generate_keypair(G1)
        b1, pub_b1 = kex.generate_keypair(G1)
        key1 = kex.derive_shared_secret(pub_b1, a1)

        a2, pub_a2 = kex.generate_keypair(G2)
        b2, pub_b2 = kex.generate_keypair(G2)
        key2 = kex.derive_shared_secret(pub_b2, a2)

        assert key1 != key2

    def test_keypair_public_not_generator(self, rfa_small):
        """Public matrix G^a should differ from G for a > 1."""
        kex = MatrixKeyExchange(rfa_small)
        G = rfa_small.random_invertible_matrix()
        priv, pub = kex.generate_keypair(G)
        # G^a ≠ G unless a == 1 (probability negligible)
        if priv != 1:
            assert pub != G

    def test_multiple_parties(self, rfa_medium):
        """Three separate pairs all agree on their respective shared secrets."""
        kex = MatrixKeyExchange(rfa_medium)
        G = rfa_medium.figure_to_matrix(rfa_medium.generate_figure())

        for _ in range(3):
            ap, apub = kex.generate_keypair(G)
            bp, bpub = kex.generate_keypair(G)
            assert kex.derive_shared_secret(bpub, ap) == kex.derive_shared_secret(apub, bp)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_demonstrate_runs(self):
        from randomized_figure_algorithm import demonstrate
        demonstrate(dim=6, prime_idx=0)   # fast smoke test
