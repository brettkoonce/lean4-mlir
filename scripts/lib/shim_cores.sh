#!/bin/bash
# shim_cores.sh — the $SHIM_PYTHON scripts/supervise.sh installs for a conf with CORE_SPLIT: run the
# shim's own interpreter ($SHIM_PYTHON_REAL) on the loaders' CPUs ($SHIM_CORES). The trainer is
# confined to its reserved cores and a producer would inherit that mask; this widens it back to the
# rest of the box. The shim, its arguments and its bytes are unchanged.
: "${SHIM_CORES:?shim_cores.sh needs SHIM_CORES}" "${SHIM_PYTHON_REAL:?shim_cores.sh needs SHIM_PYTHON_REAL}"
exec taskset -c "$SHIM_CORES" "$SHIM_PYTHON_REAL" "$@"
