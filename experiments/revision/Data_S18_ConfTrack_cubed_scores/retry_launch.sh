#!/bin/bash
# Retries launch.sh (in the folder given as $1) while no Colab GPU can be allocated (exit 4): every 5 minutes, up to 4 hours.
# Each attempt keeps its launch log as colab/attempt_N.log. Same plan, same GPU order; nothing else changes between attempts.
X="$1"; cd "$X" || exit 1; mkdir -p colab
for i in $(seq 1 48); do
  echo "ATTEMPT $i $(date -u +%FT%TZ)" >> colab/retry.log
  bash launch.sh > colab/launcher.out 2>&1; rc=$?
  cp colab/launch.log "colab/attempt_$i.log" 2>/dev/null
  echo "ATTEMPT $i rc=$rc $(date -u +%FT%TZ)" >> colab/retry.log
  [ $rc -eq 4 ] || exit $rc
  sleep 300
done
echo "GAVE_UP $(date -u +%FT%TZ)" >> colab/retry.log; exit 4
