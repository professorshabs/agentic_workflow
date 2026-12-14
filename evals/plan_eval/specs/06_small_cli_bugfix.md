---
id: 06_small_cli_bugfix
title: Small CLI Bugfix (Config Path With Spaces)
kind: small-bugfix
max_lines: 120
---
Fix a bug in our Python CLI where passing `--config "/path/with spaces/config.yaml"` fails during subprocess invocation because the path is split on whitespace instead of passed as a list argument, and exit code 2 is swallowed as exit code 0. Add a focused regression test covering paths with spaces and non-zero exit propagation. Keep the fix minimal across the affected CLI module and its test file.
