#!/bin/bash
# submit_loop.sh
#
# Usage:
#   ./submit_loop.sh [slurm_script] [array] [loop_num] [qos]
#
# Make executable:
#   chmod +x submit_loop.sh
#
# Run:
#   ./submit_loop.sh [slurm_script] [array] [loop_num] [qos]
#
# Run in background:
#   nohup ./submit_loop.sh [slurm_script] [array] [loop_num] [qos] > submit_loop.out 2>&1 &
#
# Example call:
#   nohup ./custom/slurm/submit_loop.sh custom/slurm/slurm_train.sh '1-4%4' 12 > submit_loop.out 2>&1 &
#
# Monitor:
#   tail -f submit_loop.out
#
# Stop:
#   pkill -f submit_loop.sh

# ----- GET ARGS ----------------------------------------------------
SLURM_SCRIPT=${1:-custom/slurm/slurm_train.sh}
ARRAY=${2:-1-4%4}
LOOP_NUM=${3:-12}
QOS=${4:-gpuultimate}

echo "Script: $SLURM_SCRIPT | Array: $ARRAY | Loops: $LOOP_NUM | QOS: $QOS"

# ----- GET SLURM LIMITS --------------------------------------------
SUBMIT_LIMIT=$(sacctmgr show qos format=name,maxsubmitpu -p -n | awk -F'|' -v qos="$QOS" '$1 == qos {print $2}')
RUNNING_LIMIT=$(sacctmgr show qos format=name,maxjobspu -p -n | awk -F'|' -v qos="$QOS" '$1 == qos {print $2}')

# ----- EXPAND ARRAY INTO TASK IDS ----------------------------------
# Split "1-24%4" into index spec "1-24" and throttle "4"
ARRAY_SPEC="${ARRAY%%%*}"
THROTTLE=""
[[ "$ARRAY" == *%* ]] && THROTTLE="${ARRAY#*%}"

INDICES=()
IFS=',' read -ra PARTS <<< "$ARRAY_SPEC"
for part in "${PARTS[@]}"; do
    if [[ "$part" =~ ^([0-9]+)-([0-9]+)(:([0-9]+))?$ ]]; then
        step="${BASH_REMATCH[4]:-1}"
        for ((n=BASH_REMATCH[1]; n<=BASH_REMATCH[2]; n+=step)); do
            INDICES+=("$n")
        done
    elif [[ "$part" =~ ^[0-9]+$ ]]; then
        INDICES+=("$part")
    else
        echo "ERROR: cannot parse array part '$part'"
        exit 1
    fi
done

# Sort and deduplicate
mapfile -t INDICES < <(printf '%s\n' "${INDICES[@]}" | sort -nu)
TOTAL=${#INDICES[@]}

# If no numeric limit was found, treat it as unlimited (single chunk)
if ! [[ "$SUBMIT_LIMIT" =~ ^[0-9]+$ ]]; then
    echo "WARNING: no numeric SUBMIT_LIMIT found for QOS '$QOS', not splitting"
    SUBMIT_LIMIT=$TOTAL
fi

# ----- SPLIT INTO CHUNKS -------------------------------------------
# Compress a list of numbers into Slurm syntax, e.g. 1 2 3 7 8 -> 1-3,7-8
compress() {
    local out="" start=$1 prev=$1 n
    shift
    for n in "$@"; do
        if (( n == prev + 1 )); then
            prev=$n
        else
            out+="${out:+,}$( (( start == prev )) && echo "$start" || echo "$start-$prev" )"
            start=$n
            prev=$n
        fi
    done
    out+="${out:+,}$( (( start == prev )) && echo "$start" || echo "$start-$prev" )"
    echo "$out"
}

CHUNKS=()
CHUNK_SIZES=()
for ((s=0; s<TOTAL; s+=SUBMIT_LIMIT)); do
    slice=("${INDICES[@]:s:SUBMIT_LIMIT}")
    CHUNKS+=("$(compress "${slice[@]}")${THROTTLE:+%$THROTTLE}")
    CHUNK_SIZES+=("${#slice[@]}")
done

echo "Total tasks: $TOTAL | Submit limit: $SUBMIT_LIMIT | Chunks: ${#CHUNKS[@]}"
for idx in "${!CHUNKS[@]}"; do
    echo "  chunk $((idx+1)): ${CHUNKS[$idx]} (${CHUNK_SIZES[$idx]} tasks)"
done

# ----- SUBMIT LOOPS ------------------------------------------------
for ((i=1; i<=LOOP_NUM; i++)); do
    for idx in "${!CHUNKS[@]}"; do
        chunk="${CHUNKS[$idx]}"
        size="${CHUNK_SIZES[$idx]}"

        # Wait until enough submit slots are free for this chunk
        while :; do
            CURRENT=$(squeue -u "$USER" -h -r | wc -l)
            FREE=$((SUBMIT_LIMIT - CURRENT))
            (( FREE < 0 )) && FREE=0

            if (( FREE >= size )); then
                break
            fi
            sleep 600
        done

        out=$(sbatch --qos="$QOS" --array="$chunk" "$SLURM_SCRIPT")
        echo "[$(date)] loop $i chunk $((idx+1))/${#CHUNKS[@]} ($chunk): $out" | tee -a submitted_jobs.log
        sleep 60
    done
done
