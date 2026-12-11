#!/bin/sh
# Serve the site at http://localhost:8000 and reload the browser whenever a
# file here changes, the data included.
cd "$(dirname "$0")" || exit 1
exec npx --yes browser-sync start --server --files . --port 8000 --no-open --no-notify --no-ui
