#!/usr/bin/env bash
# Imports the index patterns, saved searches, visualizations and the
# "xG model monitoring" dashboard. The starter shipped no Kibana objects,
# so every user had to click the dashboard together by hand.
set -euo pipefail
KB="${KIBANA_HOST:-http://kibana:5601}"
echo "waiting for $KB ..."
until curl -fs "$KB/api/status" | grep -q '"state":"green"'; do sleep 3; done
out=$(curl -fsS -X POST "$KB/api/saved_objects/_import?overwrite=true" \
      -H 'kbn-xsrf: true' --form file=@/kibana/xg-dashboard.ndjson)
echo "$out"
echo "$out" | grep -q '"success":true'
echo "dashboard: $KB/app/dashboards#/view/xg-monitoring"
