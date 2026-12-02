# Contributing

This repository documents a reproducible undergraduate experiment on count-based next-word prediction. Contributions that improve clarity, reproducibility, tests, or the local demo are welcome.

## Report a problem

Open a GitHub issue with your Python version, operating system, and the command or input that reproduces the problem. Include the expected behavior and the actual result. Use a small example that you wrote when sharing input text.

## Set up and test

Follow the [vocabulary setup](README.md#vocabulary-reconstruction-and-privacy) and [model build instructions](README.md#reproduce-the-experiment). In the activated environment, run the unit tests from the repository root.

```sh
python -B -m unittest discover -s tests -v
```

If a change affects evaluation, follow the [reproduction checks](reports/reproducibility.md) and compare the regenerated artifacts with the frozen records.

## Open a pull request

- Describe the change, why it matters, and the checks you ran.
- Keep the archived results and configuration in place. For a follow-up experiment, record its configuration and results separately.
- Keep the original corpus, vocabulary, trained model JSONs, and raw diagnostic exports local. Use the existing ignore rules and a synthetic example to illustrate a bug. [Publication privacy policy](reports/privacy_audit.md)
