"""Offline tests against a stub client, so the suite needs no token or network.

The load-bearing one is the counts round trip: the service answers in
bitstrings and Qiskit formats counts out of hex using the experiment header, so
a mistake there silently returns the wrong outcome labels rather than failing.
"""
from __future__ import annotations

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile

from qiskit_zksf import ENGINES, JobRejected, ZKSFProvider


class StubClient:
    """Stands in for qsim_sdk.Client, recording what it was asked to do."""

    def __init__(self, payload=None):
        self.submitted = []
        self.estimated = []
        self._payload = payload or {
            "id": "job1",
            "status": "done",
            "engine": "clifford",
            "result": {
                "counts": {"000": 531, "111": 469},
                "error_info": {"protocol": "ZCC-v0.1", "truncation_error": 0.0},
            },
        }

    def submit(self, circuit, shots=1024, engine=None, observable=None, **params):
        self.submitted.append(
            {"circuit": circuit, "shots": shots, "engine": engine,
             "observable": observable, "params": params}
        )
        return f"job{len(self.submitted)}"

    def job(self, job_id):
        return dict(self._payload, id=job_id)

    def estimate(self, circuit, shots=1024, engine=None):
        self.estimated.append({"shots": shots, "engine": engine})
        return {"engine": engine or "clifford", "predicted_cost_usd": 0.001}


@pytest.fixture
def provider(monkeypatch):
    def make(payload=None):
        stub = StubClient(payload)
        p = ZKSFProvider.__new__(ZKSFProvider)
        p._client = stub
        from qiskit_zksf.backend import ZKSFBackend
        p._backends = {
            s.backend_name: ZKSFBackend(s, stub, provider=p) for s in ENGINES
        }
        return p, stub
    return make


def ghz(n=3):
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    return qc


# ------------------------------------------------------------------- provider

def test_every_engine_is_exposed(provider):
    p, _ = provider()
    assert len(p.backends()) == len(ENGINES)
    assert {b.name for b in p.backends()} == {s.backend_name for s in ENGINES}


def test_default_backend_is_the_router(provider):
    p, _ = provider()
    assert p.backend().name == "zksf_auto"
    assert p.backend().spec.engine is None


def test_unknown_backend_lists_the_alternatives(provider):
    p, _ = provider()
    with pytest.raises(KeyError, match="zksf_auto"):
        p.backend("nope")


def test_filter_by_qubit_count_and_hardware(provider):
    p, _ = provider()
    assert all(b.num_qubits >= 100 for b in p.backends(min_num_qubits=100))
    names = {b.name for b in p.backends(hardware=True)}
    assert names == {
        "zksf_rigetti", "zksf_ionq",
        "zksf_iqm_garnet", "zksf_iqm_emerald", "zksf_aqt_ibex",
    }, "every gate QPU the service offers should be reachable from Qiskit"


# --------------------------------------------------------------------- target

def test_qubit_limits_match_the_service(provider):
    """Declared limits are the transpiler's ceiling, so one that is too LOW
    rejects a circuit locally that production would have run. zksf_exact_gpu
    shipped at 29 in 0.2.0 while the service reached 32, which is exactly that
    failure. Any change here should be checked against the engines."""
    p, _ = provider()
    expected = {
        "zksf_auto": 128,
        "zksf_exact_cpu": 29,        # MAX_STATEVECTOR_QUBITS
        "zksf_exact_gpu": 32,        # H100 tier ceiling, not the 30-qubit tier
        "zksf_exact_tpu": 29,        # one chip's memory, single precision
        "zksf_mps": 128,             # MPS_MAX_QUBITS
        "zksf_mps_aer": 63,          # Aer's own ceiling for this method
        "zksf_noisy": 29,            # same statevector bound
        "zksf_rigetti": 108,         # Cepheus-1-108Q
        "zksf_ionq": 36,             # Forte Enterprise 1
        "zksf_iqm_garnet": 20,       # braket_qpu.DEVICES max_qubits
        "zksf_iqm_emerald": 54,
        "zksf_aqt_ibex": 12,
    }
    for name, limit in expected.items():
        assert p.backend(name).num_qubits == limit, f"{name} limit drifted"


def test_the_tpu_is_a_backend_and_is_named_not_chosen(provider):
    p, stub = provider()
    p.backend("zksf_exact_tpu").run(ghz(3), shots=10)
    p.backend("zksf_auto").run(ghz(3), shots=10)
    assert [s["engine"] for s in stub.submitted] == ["exact.tpu", None]
    assert "zksf_exact_tpu" not in {b.name for b in p.backends(hardware=True)}


def test_the_tpu_backend_refuses_a_reset_before_it_is_sent(provider):
    """It samples the state once, at the end. The service refuses a reset, and
    the transpiler can say so first."""
    p, _ = provider()
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.reset(0)
    qc.measure(0, 0)
    with pytest.raises(Exception, match="reset"):
        transpile(qc, p.backend("zksf_exact_tpu"))
    assert "reset" in transpile(qc, p.backend("zksf_exact_cpu")).count_ops()


def test_transpiling_does_not_widen_a_circuit(provider):
    """A statevector doubles with every qubit, and so does its cost."""
    p, _ = provider()
    for name in ("zksf_exact_cpu", "zksf_exact_gpu", "zksf_exact_tpu"):
        assert transpile(ghz(3), p.backend(name)).num_qubits == 3


def test_stabilizer_backend_advertises_no_non_clifford_gate(provider):
    """Otherwise the transpiler would happily emit a T gate for an engine that
    cannot represent one, and the rejection would arrive from the server."""
    p, _ = provider()
    ops = p.backend("zksf_clifford").target.operation_names
    assert "t" not in ops and "rz" not in ops
    assert {"h", "cx", "s", "measure"} <= set(ops)


def test_universal_backend_advertises_rotations_and_qaoa_gates(provider):
    p, _ = provider()
    ops = p.backend("zksf_mps").target.operation_names
    assert {"t", "rz", "rzz", "ccx", "measure"} <= set(ops)


def test_circuits_transpile_against_the_target(provider):
    p, _ = provider()
    out = transpile(ghz(3), p.backend("zksf_mps"))
    assert out.num_qubits <= 128


# ------------------------------------------------------------------- dispatch

def test_engine_is_passed_through_on_submit(provider):
    p, stub = provider()
    p.backend("zksf_pauli").run(ghz(3), shots=500)
    assert stub.submitted[0]["engine"] == "pauli.cpu"
    assert stub.submitted[0]["shots"] == 500


def test_router_backend_sends_no_engine(provider):
    p, stub = provider()
    p.backend().run(ghz(3))
    assert stub.submitted[0]["engine"] is None


def test_extra_options_reach_the_engine_as_params(provider):
    p, stub = provider()
    p.backend("zksf_mps").run(ghz(3), shots=100, certified=True)
    assert stub.submitted[0]["params"] == {"certified": True}


def test_unset_flags_are_not_sent(provider):
    """certified defaults to False; sending it would make every job look like
    an explicit opt-out rather than a default."""
    p, stub = provider()
    p.backend("zksf_mps").run(ghz(3))
    assert stub.submitted[0]["params"] == {}


def test_several_circuits_become_several_jobs(provider):
    p, stub = provider()
    job = p.backend("zksf_mps").run([ghz(3), ghz(3)])
    assert len(stub.submitted) == 2
    assert len(job.job_ids) == 2


def test_empty_input_is_rejected_locally(provider):
    p, _ = provider()
    with pytest.raises(ValueError):
        p.backend().run([])


# -------------------------------------------------------------------- results

def test_counts_survive_the_round_trip(provider):
    """The service answers in bitstrings, Qiskit formats counts out of hex via
    the header. Getting this wrong returns plausible but wrong labels."""
    p, _ = provider()
    counts = p.backend("zksf_clifford").run(ghz(3)).result().get_counts()
    assert counts == {"000": 531, "111": 469}


def test_wider_registers_keep_their_leading_zeros(provider):
    """hex() drops leading zeros, so a 5-bit outcome of 00011 must come back
    as 00011 and not 11."""
    payload = {
        "id": "j", "status": "done", "engine": "exact.cpu",
        "result": {"counts": {"00011": 7, "00000": 3}, "error_info": {}},
    }
    p, _ = provider(payload)
    qc = QuantumCircuit(5, 5)
    qc.measure(range(5), range(5))
    assert p.backend("zksf_exact_cpu").run(qc).result().get_counts() == {
        "00011": 7, "00000": 3
    }


@pytest.mark.parametrize("sizes", [(1, 1), (2, 1), (1, 2), (3, 2), (1, 2, 2)])
@pytest.mark.parametrize("space", [" ", ""])
def test_registers_are_written_as_qiskit_writes_them(provider, sizes, space):
    """Some engines put a space between registers and some do not. Reading the
    first kind used to fail after the run had been paid for, and the second came
    back without the spaces a local simulator gives."""
    from qiskit.providers.basic_provider import BasicSimulator

    qc = QuantumCircuit(QuantumRegister(sum(sizes)),
                        *(ClassicalRegister(n, f"r{i}") for i, n in enumerate(sizes)))
    qc.x(0)
    qc.x(sum(sizes) - 1)
    qc.measure(range(sum(sizes)), range(sum(sizes)))
    local = BasicSimulator().run(qc, shots=10).result().get_counts()
    (outcome,) = local
    payload = {"id": "j", "status": "done", "engine": "exact.tpu",
               "result": {"counts": {outcome.replace(" ", space): 10}, "error_info": {}}}
    p, _ = provider(payload)
    assert p.backend("zksf_exact_tpu").run(qc).result().get_counts() == local


def test_error_info_is_reachable(provider):
    p, _ = provider()
    job = p.backend("zksf_clifford").run(ghz(3))
    assert job.error_info(0)["protocol"] == "ZCC-v0.1"
    assert job.error_info()[0]["truncation_error"] == 0.0


def test_error_info_also_rides_on_the_result(provider):
    p, _ = provider()
    result = p.backend("zksf_clifford").run(ghz(3)).result()
    assert result.results[0].metadata["error_info"]["protocol"] == "ZCC-v0.1"


def test_expectation_value_is_preserved(provider):
    payload = {
        "id": "j", "status": "done", "engine": "pauli.cpu",
        "result": {"counts": {}, "expectation": 1.0,
                   "error_info": {"error_bound": 0.0}},
    }
    p, _ = provider(payload)
    job = p.backend("zksf_pauli").run(ghz(3), observable=[[1.0, "ZZZ"]])
    assert job.result().results[0].data.expectation == 1.0


def test_rejection_explains_itself(provider):
    payload = {"id": "j", "status": "rejected",
               "reason": "intractable classically at this structure"}
    p, _ = provider(payload)
    job = p.backend("zksf_mps").run(ghz(3))
    with pytest.raises(JobRejected, match="intractable"):
        job.result()


def test_engine_failure_surfaces_as_an_error(provider):
    payload = {"id": "j", "status": "error", "error": "worker died"}
    p, _ = provider(payload)
    with pytest.raises(RuntimeError, match="worker died"):
        p.backend("zksf_mps").run(ghz(3)).result()


def test_raw_records_are_available(provider):
    p, _ = provider()
    assert p.backend("zksf_clifford").run(ghz(3)).raw()[0]["engine"] == "clifford"


def test_estimate_uses_the_named_backend(provider):
    p, stub = provider()
    p.estimate(ghz(3), shots=10, backend="zksf_ionq")
    assert stub.estimated[0]["engine"] == "qpu.ionq"
