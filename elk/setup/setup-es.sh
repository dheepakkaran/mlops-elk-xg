#!/usr/bin/env bash
# Runs once before Logstash starts: installs the xg-* index template so the
# very first document already gets the right field types. (Without it,
# Elasticsearch guesses types from the first value it sees: a Brier score
# first logged as 0 would be mapped as an integer.)
set -euo pipefail
ES="${ES_HOST:-http://elasticsearch:9200}"
echo "waiting for $ES ..."
until curl -fs "$ES/_cluster/health?wait_for_status=yellow&timeout=5s" >/dev/null; do sleep 2; done
echo "installing index template xg"
out=$(curl -fsS -X PUT "$ES/_index_template/xg" -H 'Content-Type: application/json' \
      --data-binary @/setup/index-template.json)
echo "$out"
echo "$out" | grep -q '"acknowledged":true'
echo "setup done"
