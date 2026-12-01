#!/bin/bash
# Start and stop a local Neo4j 5.26 instance with Apptainer.
# Usage: source scripts/neo4j_local.sh; neo4j_start <instance_dir> <bolt_port>; ...; neo4j_stop <instance_dir>
# Requires NEO4J_SIF (path to a neo4j:5.26 Apptainer image) and NEO4J_PASSWORD.
neo4j_start() {
  local D=$1 PORT=$2
  mkdir -p "$D/data" "$D/logs" "$D/run"
  [ -d "$D/conf" ] || apptainer exec "$NEO4J_SIF" cp -r /var/lib/neo4j/conf "$D/conf"
  APPTAINERENV_NEO4J_AUTH="neo4j/$NEO4J_PASSWORD" \
  APPTAINERENV_NEO4J_server_bolt_listen__address="127.0.0.1:$PORT" \
  APPTAINERENV_NEO4J_server_bolt_advertised__address="127.0.0.1:$PORT" \
  APPTAINERENV_NEO4J_server_http_enabled=false \
  APPTAINERENV_NEO4J_server_https_enabled=false \
  APPTAINERENV_NEO4J_server_memory_heap_initial__size=1G \
  APPTAINERENV_NEO4J_server_memory_heap_max__size=2G \
  APPTAINERENV_NEO4J_server_memory_pagecache_size=1G \
  APPTAINERENV_NEO4J_dbms_usage__report_enabled=false \
  nohup apptainer run --cleanenv --writable-tmpfs --bind "$D/data:/data" --bind "$D/logs:/logs" \
    --bind "$D/conf:/var/lib/neo4j/conf" "$NEO4J_SIF" neo4j > "$D/logs/console.log" 2>&1 &
  echo $! > "$D/run/pid"
  export NEO4J_URI="bolt://127.0.0.1:$PORT" NEO4J_USER=neo4j
  for i in $(seq 1 90); do
    if grep -q "Started." "$D/logs/console.log" 2>/dev/null; then echo "neo4j up on $NEO4J_URI"; return 0; fi
    sleep 2
  done
  echo "neo4j failed to start; see $D/logs/console.log"; return 1
}
neo4j_stop() {
  local D=$1
  [ -f "$D/run/pid" ] && kill "$(cat "$D/run/pid")" 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "bind $D/data" >/dev/null || break; sleep 2; done
  pkill -f "bind $D/data" 2>/dev/null; echo "neo4j stopped ($D)"
}
