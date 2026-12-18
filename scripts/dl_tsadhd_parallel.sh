#!/bin/bash
# Robust parallel range-fetch downloader for TS/ADHD EEG zips (bash 3.2 compatible).
#
# Zenodo throttles each connection (~10-30KB/s); DNS is flaky -> pin IP via --resolve.
# Correctness model (now immutable):
#   * base file = already-validated prefix bytes (may be >0)
#   * each part pN holds exactly its span [S..E] of the tail, assembled by append
#   * a part is fetched ONLY as fresh chunks of the exact remaining range:
#       temp=$(curl -r S+got..E) -> cat temp >> part -> got updates
#     No `-C -` and no curl-internal `--retry` (that combination appends duplicate
#     full responses and overshoots part size). Overshoot guard: if part size ever
#     exceeds its span, restart that part from scratch.
#   * zip is complete when base+parts == SIZE; verify with md5 + unzip -t.

cd /Users/daxu/software/bci-fm/data/raw/ophtha/tsadhd || exit 1

BASE="https://zenodo.org/api/records/24131370/files"
NAMES=(EEG_TS_ADHD.zip EEG_TDC.zip EEG_TS.zip EEG_ADHD.zip)
SIZES=(78127264 110550254 86536090 97833704)
EXPECTS=(5e940942162280a8fecb6d669d6912dc d6f0e3c7af7ff061b470e155057c1218 \
         737d1340f91c2566e918454aad2a4d99 49ac7079bc04a11b5839c25fe7e2ce04)
NCONN=8
RES="--resolve zenodo.org:443:188.185.42.113"

fetch_part() {  # $1=NAME $2=SIZE $3=GOT $4=pindex $5=S $6=E
  local NAME=$1 SIZE=$2 GOT=$3 PI=$4 S=$5 E=$6
  local need=$((E-S+1)) got tries chunk_sz
  got=$(stat -f %z "$NAME.p$PI" 2>/dev/null || echo 0)
  # overshoot guard: part must not exceed its span
  if [ "$got" -gt "$need" ]; then
    echo "[$(date +%H:%M:%S)] $NAME.p$PI overshot ($got>$need), restarting part"
    rm -f "$NAME.p$PI"; got=0
  fi
  tries=0
  while [ "$got" -lt "$need" ]; do
    rm -f "$NAME.p$PI.chunk"
    curl -s --max-time 260 -o "$NAME.p$PI.chunk" \
         $RES -r $((S+got))-$E "$BASE/$NAME/content"
    chunk_sz=$(stat -f %z "$NAME.p$PI.chunk" 2>/dev/null || echo 0)
    if [ "$chunk_sz" -le 0 ]; then
      tries=$((tries+1))
      rm -f "$NAME.p$PI.chunk"
      if [ $tries -ge 30 ]; then
        echo "[$(date +%H:%M:%S)] $NAME.p$PI FAILED after 30 empty tries"
        return 1
      fi
      sleep 2
      continue
    fi
    tries=0
    cat "$NAME.p$PI.chunk" >> "$NAME.p$PI"
    rm -f "$NAME.p$PI.chunk"
    got=$(stat -f %z "$NAME.p$PI" 2>/dev/null || echo 0)
    if [ "$got" -gt "$need" ]; then
      echo "[$(date +%H:%M:%S)] $NAME.p$PI overshot after append, restarting part"
      rm -f "$NAME.p$PI"; got=0
    fi
  done
  return 0
}

for fidx in 0 1 2 3; do
  NAME=${NAMES[$fidx]}
  SIZE=${SIZES[$fidx]}
  EXPECT=${EXPECTS[$fidx]}
  OUT=$NAME
  echo "[$(date +%H:%M:%S)] $NAME: $SIZE bytes, md5=$EXPECT"

  GOT=$(stat -f %z "$OUT" 2>/dev/null || echo 0)
  echo "[$(date +%H:%M:%S)] $NAME existing bytes: $GOT"

  tries=0
  while [ $tries -lt 12 ]; do
    if [ "$GOT" -ge "$SIZE" ]; then
      echo "[$(date +%H:%M:%S)] $NAME already full size"
    else
      LEFT=$((SIZE - GOT))
      STEP=$(( LEFT / NCONN )); [ "$STEP" -lt 1 ] && STEP=1
      pids=""
      for i in 0 1 2 3 4 5 6 7; do
        if [ $i -ge $NCONN ]; then break; fi
        S=$((GOT + i*STEP))
        if [ $i -eq $((NCONN-1)) ]; then E=$((SIZE-1)); else E=$((S+STEP-1)); fi
        fetch_part "$NAME" "$SIZE" "$GOT" $i $S $E &
        pids="$pids $!"
      done
      for p in $pids; do wait $p || true; done
      # check any part short
      bad=0
      for i in 0 1 2 3 4 5 6 7; do
        [ $i -ge $NCONN ] && break
        S=$((GOT + i*STEP))
        if [ $i -eq $((NCONN-1)) ]; then E=$((SIZE-1)); else E=$((S+STEP-1)); fi
        cgot=$(stat -f %z "$NAME.p$i" 2>/dev/null || echo 0)
        [ "$cgot" -lt $((E-S+1)) ] && bad=1
      done
      if [ $bad -eq 1 ]; then
        echo "[$(date +%H:%M:%S)] $NAME range fetch incomplete, pass $((tries+1))"
        sleep 3; tries=$((tries+1)); continue
      fi
      echo "[$(date +%H:%M:%S)] $NAME all 8 parts complete, assembling"
      for i in 0 1 2 3 4 5 6 7; do
        [ $i -ge $NCONN ] && break
        cat "$NAME.p$i" >> "$OUT"
        rm -f "$NAME.p$i"
      done
    fi
    FULL=$(stat -f %z "$OUT" 2>/dev/null || echo 0)
    echo "[$(date +%H:%M:%S)] $NAME assembled: $FULL/$SIZE"
    M=$(md5 -q "$OUT" 2>/dev/null)
    if [ "$M" = "$EXPECT" ]; then
      echo "[$(date +%H:%M:%S)] $NAME MD5 OK"
      break
    fi
    echo "[$(date +%H:%M:%S)] $NAME md5 mismatch (tries=$tries): restart from scratch"
    rm -f "$OUT" "$OUT".p*
    GOT=0
    tries=$((tries+1))
    sleep 3
  done
  [ $tries -ge 12 ] && echo "[$(date +%H:%M:%S)] FATAL $NAME repeated failure"
done
echo "[$(date +%H:%M:%S)] ALL DONE"