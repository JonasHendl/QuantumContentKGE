"""
Regression tests capturing PennyLane circuit outputs.
These tests run the current PennyLane circuits with deterministic inputs/weights
and store the expected outputs. After migrating to pure JAX, the same tests
verify output parity (the new implementation must match within float32 tolerance).

Gate decomposition reference (from PennyLane 0.39.0):
- StronglyEntanglingLayers: Rot(RZ,RY,RZ) on each wire + CNOT chain with shifting ranges
- SimplifiedTwoDesign: RY on each wire + CZ entanglers in alternating pairs
- AmplitudeEmbedding: sets statevector amplitudes directly (in jax-jit mode, no normalization)
- AngleEmbedding: RX rotation on each wire
- Rot(phi, theta, omega) = RZ(phi) @ RY(theta) @ RZ(omega)
"""
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", False)

from src.jax_quantum.circuits import (
    three_step_circuit,
    fqce_circuit,
    circuit,
    efficient_circuit,
)

ATOL = 1e-5  # float32 tolerance


# ---- Fixtures ----

@pytest.fixture
def rng_key():
    return jax.random.PRNGKey(42)


def make_strongly_entangling_weights(n_layers, n_wires, key=0):
    """Shape: (n_layers, n_wires, 3) — matches qml.StronglyEntanglingLayers."""
    return jax.random.normal(jax.random.PRNGKey(key), shape=(n_layers, n_wires, 3)) * 0.5


def make_simplified_two_design_weights(n_layers, n_wires, key=0):
    """Shape: [(n_wires,), (n_layers, n_wires-1, 2)] — matches qml.SimplifiedTwoDesign."""
    k1, k2 = jax.random.split(jax.random.PRNGKey(key))
    initial_layer = jax.random.normal(k1, shape=(n_wires,)) * 0.5
    weights = jax.random.normal(k2, shape=(n_layers, n_wires - 1, 2)) * 0.5
    return [initial_layer, weights]


def make_inputs(n_qubits, key=0):
    """Create (2, 2^n_qubits) shaped inputs for amplitude embedding.
    First row = subject, second row = object."""
    k = jax.random.PRNGKey(key)
    dim = 2 ** n_qubits
    return jax.random.normal(k, shape=(2, dim)) * 0.5


def make_angle_inputs(n_qubits, key=0):
    """Create (2, n_qubits) shaped inputs for angle embedding."""
    k = jax.random.PRNGKey(key)
    return jax.random.normal(k, shape=(2, n_qubits)) * 0.5


# ---- Test: Individual circuit outputs are deterministic ----

class TestThreeStepCircuit:
    """three_step_circuit: 3 weight blocks (head, relation, tail).
    Uses strongly_entangling_block (AmplitudeEmbedding + SEL) for head/tail,
    strongly_entangling_layers (SEL only) for relation."""

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (3, 2), (4, 1), (5, 1)])
    def test_deterministic_output(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=10)
        # Three weight blocks, each (n_layers, n_qubits, 3)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=0)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=1)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=2)
        weights = (w0, w1, w2)

        result1 = three_step_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        result2 = three_step_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert jnp.allclose(result1, result2, atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (4, 2)])
    def test_output_shape(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=10)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=0)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=1)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=2)
        weights = (w0, w1, w2)

        result = three_step_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        # Output is probabilities on wire 0: shape (2,)
        assert result.shape == (2,)
        # Probabilities sum to 1
        assert jnp.allclose(jnp.sum(result), 1.0, atol=ATOL)

    def test_output_values_3q_1l(self, rng_key):
        """Regression anchor: exact PennyLane output for 3 qubits, 1 layer."""
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=10)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=0)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=1)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=2)
        weights = (w0, w1, w2)

        result = three_step_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        expected = jnp.array([0.66419709, 0.33580267])
        assert jnp.allclose(result, expected, atol=ATOL)


class TestFQCECircuit:
    """fqce_circuit: 3 weight blocks, all using strongly_entangling_layers (no embedding)."""

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (3, 2), (4, 1)])
    def test_deterministic_output(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=20)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=10)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=11)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=12)
        weights = (w0, w1, w2)

        result1 = fqce_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        result2 = fqce_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert jnp.allclose(result1, result2, atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (4, 2)])
    def test_output_shape(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=20)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=10)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=11)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=12)
        weights = (w0, w1, w2)

        result = fqce_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert result.shape == (2,)
        assert jnp.allclose(jnp.sum(result), 1.0, atol=ATOL)


class TestStronglyEntanglingCircuit:
    """circuit: 2 weight blocks, both using strongly_entangling_block."""

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (3, 2), (4, 1), (5, 1)])
    def test_deterministic_output(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=30)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=20)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=21)
        weights = (w0, w1)

        result1 = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        result2 = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert jnp.allclose(result1, result2, atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (4, 2)])
    def test_output_shape(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=30)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=20)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=21)
        weights = (w0, w1)

        result = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert result.shape == (2,)
        assert jnp.allclose(jnp.sum(result), 1.0, atol=ATOL)


class TestEfficientCircuit:
    """efficient_circuit: 2 weight blocks using efficient_block (AngleEmbedding + SimplifiedTwoDesign)."""

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (3, 2), (4, 1)])
    def test_deterministic_output(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_angle_inputs(n_qubits, key=40)
        w0 = make_simplified_two_design_weights(n_layers, n_qubits, key=30)
        w1 = make_simplified_two_design_weights(n_layers, n_qubits, key=31)
        weights = (w0, w1)

        result1 = efficient_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        result2 = efficient_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert jnp.allclose(result1, result2, atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers", [(3, 1), (4, 2)])
    def test_output_shape(self, n_qubits, n_layers, rng_key):
        max_wire = n_qubits
        inputs = make_angle_inputs(n_qubits, key=40)
        w0 = make_simplified_two_design_weights(n_layers, n_qubits, key=30)
        w1 = make_simplified_two_design_weights(n_layers, n_qubits, key=31)
        weights = (w0, w1)

        result = efficient_circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert result.shape == (2,)
        assert jnp.allclose(jnp.sum(result), 1.0, atol=ATOL)


# ---- Test: Exact reference values (PennyLane 0.39.0, float32) ----

class TestReferenceValues:
    """Hard-coded regression values captured from PennyLane.
    After migration to pure JAX, these verify exact numerical parity."""

    @pytest.mark.parametrize("n_qubits,n_layers,expected", [
        (3, 1, [0.66419709, 0.33580267]),
        (3, 2, [0.60957187, 0.39042792]),
        (4, 1, [0.48197937, 0.51802009]),
    ])
    def test_three_step_reference(self, n_qubits, n_layers, expected, rng_key):
        inputs = make_inputs(n_qubits, key=10)
        weights = tuple(make_strongly_entangling_weights(n_layers, n_qubits, key=k) for k in [0, 1, 2])
        result = three_step_circuit(inputs, weights, n_qubits, rng_key, dropout=0.0)
        assert jnp.allclose(result, jnp.array(expected), atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers,expected", [
        (3, 1, [0.60332823, 0.39667183]),
        (3, 2, [0.24599816, 0.75400174]),
    ])
    def test_fqce_reference(self, n_qubits, n_layers, expected, rng_key):
        inputs = make_inputs(n_qubits, key=20)
        weights = tuple(make_strongly_entangling_weights(n_layers, n_qubits, key=k) for k in [10, 11, 12])
        result = fqce_circuit(inputs, weights, n_qubits, rng_key, dropout=0.0)
        assert jnp.allclose(result, jnp.array(expected), atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers,expected", [
        (3, 1, [0.44694370, 0.55305618]),
        (3, 2, [0.44812787, 0.55187207]),
        (4, 1, [0.28964999, 0.71034920]),
    ])
    def test_circuit_reference(self, n_qubits, n_layers, expected, rng_key):
        inputs = make_inputs(n_qubits, key=30)
        weights = tuple(make_strongly_entangling_weights(n_layers, n_qubits, key=k) for k in [20, 21])
        result = circuit(inputs, weights, n_qubits, rng_key, dropout=0.0)
        assert jnp.allclose(result, jnp.array(expected), atol=ATOL)

    @pytest.mark.parametrize("n_qubits,n_layers,expected", [
        (3, 1, [0.73357201, 0.26642773]),
        (3, 2, [0.79432619, 0.20567352]),
        (4, 1, [0.95079046, 0.04920934]),
    ])
    def test_efficient_reference(self, n_qubits, n_layers, expected, rng_key):
        inputs = make_angle_inputs(n_qubits, key=40)
        w0 = make_simplified_two_design_weights(n_layers, n_qubits, key=30)
        w1 = make_simplified_two_design_weights(n_layers, n_qubits, key=31)
        result = efficient_circuit(inputs, (w0, w1), n_qubits, rng_key, dropout=0.0)
        assert jnp.allclose(result, jnp.array(expected), atol=ATOL)


# ---- Test: Gradients flow correctly ----

class TestGradients:
    """Verify jax.value_and_grad works through each circuit type."""

    def test_three_step_gradient(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=50)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=40)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=41)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=42)
        weights = [w0, w1, w2]

        def loss_fn(w):
            # Concatenate like the real code does, then split for the circuit
            probs = three_step_circuit(inputs, (w[0], w[1], w[2]), max_wire, rng_key, dropout=0.0)
            return probs[0]

        loss, grads = jax.value_and_grad(loss_fn)(weights)
        assert jnp.isfinite(loss)
        for g in grads:
            assert g.shape == w0.shape
            assert jnp.all(jnp.isfinite(g))
            # Gradients should not all be zero (circuit is non-trivial)
            assert jnp.any(g != 0.0)

    def test_fqce_gradient(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=51)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=43)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=44)
        w2 = make_strongly_entangling_weights(n_layers, n_qubits, key=45)
        weights = [w0, w1, w2]

        def loss_fn(w):
            probs = fqce_circuit(inputs, (w[0], w[1], w[2]), max_wire, rng_key, dropout=0.0)
            return probs[0]

        loss, grads = jax.value_and_grad(loss_fn)(weights)
        assert jnp.isfinite(loss)
        for g in grads:
            assert jnp.all(jnp.isfinite(g))
            assert jnp.any(g != 0.0)

    def test_strongly_entangling_gradient(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=52)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=46)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=47)
        weights = [w0, w1]

        def loss_fn(w):
            probs = circuit(inputs, (w[0], w[1]), max_wire, rng_key, dropout=0.0)
            return probs[0]

        loss, grads = jax.value_and_grad(loss_fn)(weights)
        assert jnp.isfinite(loss)
        for g in grads:
            assert jnp.all(jnp.isfinite(g))
            assert jnp.any(g != 0.0)

    def test_efficient_gradient(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_angle_inputs(n_qubits, key=53)
        w0 = make_simplified_two_design_weights(n_layers, n_qubits, key=48)
        w1 = make_simplified_two_design_weights(n_layers, n_qubits, key=49)
        weights = [w0, w1]

        def loss_fn(w):
            probs = efficient_circuit(inputs, (w[0], w[1]), max_wire, rng_key, dropout=0.0)
            return probs[0]

        loss, grads = jax.value_and_grad(loss_fn)(weights)
        assert jnp.isfinite(loss)
        # SimplifiedTwoDesign weights are a list of two arrays
        for g_pair in grads:
            for g in g_pair:
                assert jnp.all(jnp.isfinite(g))


# ---- Test: Batched execution via vmap ----

class TestVmap:
    """Verify vmap over batch dimension works (matches QuantumSimulation.forward pattern)."""

    def test_vmap_three_step(self, rng_key):
        n_qubits, n_layers, batch_size = 3, 1, 4
        max_wire = n_qubits
        # Batched inputs: (batch, 2, 2^n)
        inputs = jax.random.normal(jax.random.PRNGKey(60), (batch_size, 2, 2**n_qubits))
        # Per-sample weights (like no_aggregation mode): (batch, n_layers, n_qubits, 3)
        w0 = jax.random.normal(jax.random.PRNGKey(61), (batch_size, n_layers, n_qubits, 3)) * 0.5
        w1 = jax.random.normal(jax.random.PRNGKey(62), (batch_size, n_layers, n_qubits, 3)) * 0.5
        w2 = jax.random.normal(jax.random.PRNGKey(63), (batch_size, n_layers, n_qubits, 3)) * 0.5
        weights = (w0, w1, w2)
        dropout_keys = jax.random.split(rng_key, batch_size)

        expanded = jax.vmap(three_step_circuit, in_axes=(0, 0, None, 0, None))
        result = expanded(inputs, weights, max_wire, dropout_keys, 0.0)
        assert result.shape == (batch_size, 2)
        assert jnp.allclose(jnp.sum(result, axis=1), jnp.ones(batch_size), atol=ATOL)

    def test_vmap_circuit_shared_weights(self, rng_key):
        """Test vmap with shared weights (non-no_aggregation mode)."""
        n_qubits, n_layers, batch_size = 3, 1, 4
        max_wire = n_qubits
        inputs = jax.random.normal(jax.random.PRNGKey(70), (batch_size, 2, 2**n_qubits))
        # Shared weights (not batched)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=70)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=71)
        weights = (w0, w1)
        dropout_keys = jax.random.split(rng_key, batch_size)

        expanded = jax.vmap(circuit, in_axes=(0, None, None, 0, None))
        result = expanded(inputs, weights, max_wire, dropout_keys, 0.0)
        assert result.shape == (batch_size, 2)
        assert jnp.allclose(jnp.sum(result, axis=1), jnp.ones(batch_size), atol=ATOL)

    def test_vmap_gradient(self, rng_key):
        """Test that gradients work through vmapped circuit."""
        n_qubits, n_layers, batch_size = 3, 1, 4
        max_wire = n_qubits
        inputs = jax.random.normal(jax.random.PRNGKey(80), (batch_size, 2, 2**n_qubits))
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=80)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=81)
        dropout_keys = jax.random.split(rng_key, batch_size)

        def loss_fn(weights):
            expanded = jax.vmap(circuit, in_axes=(0, None, None, 0, None))
            result = expanded(inputs, weights, max_wire, dropout_keys, 0.0)
            # Simulates calc_prob_spo: 2*probs[:,0] - 1, then MSE loss
            scores = 2 * result[:, 0] - 1
            return jnp.mean(scores ** 2)

        loss, grads = jax.value_and_grad(loss_fn)((w0, w1))
        assert jnp.isfinite(loss)
        for g in grads:
            assert jnp.all(jnp.isfinite(g))


# ---- Test: Dropout ----

class TestDropout:
    """Verify dropout changes output and zero dropout doesn't."""

    def test_no_dropout_is_deterministic(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=90)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=90)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=91)
        weights = (w0, w1)

        r1 = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        r2 = circuit(inputs, weights, max_wire, jax.random.PRNGKey(999), dropout=0.0)
        # Same result regardless of rng_key when dropout=0
        assert jnp.allclose(r1, r2, atol=ATOL)

    def test_dropout_changes_output(self, rng_key):
        n_qubits, n_layers = 3, 1
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=91)
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=92)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=93)
        weights = (w0, w1)

        r_no_drop = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        r_with_drop = circuit(inputs, weights, max_wire, rng_key, dropout=0.5)
        # With 50% dropout, output should differ
        assert not jnp.allclose(r_no_drop, r_with_drop, atol=1e-3)


# ---- Test: Different qubit counts ----

class TestDifferentQubitCounts:
    """Verify circuits work with different qubit counts."""

    @pytest.mark.parametrize("n_qubits", [3, 4, 5, 6])
    def test_circuit_works_with_different_qubit_counts(self, n_qubits, rng_key):
        max_wire = n_qubits
        inputs = make_inputs(n_qubits, key=100 + n_qubits)
        n_layers = 1
        w0 = make_strongly_entangling_weights(n_layers, n_qubits, key=100)
        w1 = make_strongly_entangling_weights(n_layers, n_qubits, key=101)
        weights = (w0, w1)

        result = circuit(inputs, weights, max_wire, rng_key, dropout=0.0)
        assert result.shape == (2,)
        assert jnp.allclose(jnp.sum(result), 1.0, atol=ATOL)
