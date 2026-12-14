# Offline tests

Use a clean Python 3.12 environment. From this directory run

```sh
python -m pip install -r requirements-test.txt
PYTHONPATH=src python -m pytest -q -rs tests
```

The pinned CPU run collects 98 tests. With the public configuration 95 pass
and three IC audit tests skip because they require an approved, populated
production workspace. Pytest prints the reason for each skip. Torch is required
for the full offline run. A minimal NumPy/SciPy/pytest environment skips the
two neural-network test modules. Missing manifest files are errors.

The seven design manifests and the imported maintenance modules come from
[21cm-reionization-emulator at da117fc](https://github.com/HainaHuang729/21cm-reionization-emulator/tree/da117fc0a3eba01333d6cd7b0a1fac09b3cd4ca7).
These are design rows, without simulation labels. The tests verify the
manifest hashes, generate the empty-ledger status in a temporary directory,
and mock subprocesses including notifications. The offline adapter uses
five functions extracted verbatim from the contract-pinned likelihood
module, with an injected optical-depth callback and coeval stub.

## Original deployment

On a provisioned installation with the original paths, data and native
hashes in the contracts, run the following to exercise source verification
and the original postprocessing module.

```sh
BT_NATIVE_TESTS=1 PYTHONPATH=src python -m pytest -q -rs tests
```

The IC tests additionally require the approved production budget and
schedule in that workspace. Neither command submits simulations. Passing
these tests does not establish simulator or posterior accuracy.
