# Contributing

Issues and pull requests are welcome. For security problems, follow the [security policy](https://github.com/sahandsafizadeh/qeep/security/policy) instead.

## Checks

Install the linters once with `make install_linters`. Before opening a pull request, run:

```bash
make fmt
make lint
make test
```

`make test` runs the tests with the race detector and requires at least **89%** coverage.

## CUDA changes

CI runs without GPU. If your change touches CUDA codes, build CUDA libraries and run all the checks above again with the `cuda` build tag on a machine with a GPU:

```bash
make cuda
make fmt lint test QEEP_BUILD_TAGS=cuda
```

## Pull request titles

Titles must follow `type(scope): subject`, for example `feat(tensor): add saving and loading`.

- `type` is one of `feat`, `fix`, `test`, `perf`, `refactor` or `docs`.
- `scope` is a single word.
- `subject` is at most 50 characters.
