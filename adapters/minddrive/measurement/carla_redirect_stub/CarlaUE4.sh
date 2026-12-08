#!/bin/sh
# The host-CARLA redirect launcher intercepts this exact command before execution.
# If this script runs, the launcher safety boundary has failed.
echo "host_carla_redirect stub must never execute" >&2
exit 90
