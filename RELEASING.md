# Releasing

1. Run `python scripts/check_prices.py` and settle any differences.
2. Set `__version__` in `src/rebill/__init__.py` (the only place it lives) and
   date the matching section in `CHANGELOG.md`.
3. If `--json` output changed incompatibly, bump `JSON_FORMAT` in `cli.py`,
   update `docs/json.md` and `tests/test_json_format.py`, and say so in the
   change log.
4. Push and wait for CI, including the `package` job, which builds the sdist and
   wheel, runs `twine check` and smoke-tests the installed wheel.
5. Tag `vX.Y.Z`. The `release` workflow builds the package, checks that the
   tag matches the version, and publishes to PyPI from the `pypi` environment.
6. Set `__version__` to the next `.dev0`.
