#!/bin/sh
# End-to-end check of `restart` through the runner: a case run for 2 N base
# steps in one go, against N steps, a checkpoint, and N more steps from it.
# The two final checkpoints (state of every level, hierarchy, counters, free
# bodies) must be the same file, byte for byte, and the body log and the
# diagnostics log of the restarted run must end like those of the other one
# (the log: all columns but the wall-clock ones).
#
# usage: tools/restart_check.sh <case.ini> <N> [cpu|hybrid]
#        (RUN=<path to the runner>, default ./build/run)
set -e
case=$1
n=$2
backend=$3
run=${RUN:-./build/run}
dir=out/restart_check
rm -rf "$dir"
mkdir -p "$dir"

mk() { # name, steps, checkpoint to restart from ('' = none)
    {
        [ -n "$backend" ] && echo "backend = $backend"
        [ -n "$3" ] && echo "restart = $3"
        if [ -n "$backend" ]; then
            grep -v -E '^(restart|backend)[ =]' "$case"
        else
            grep -v -E '^restart[ =]' "$case"
        fi
        # (a key given twice: the last one wins)
        printf '\n[output]\nframes = 0\nevery = 0\ncheckpoint_every = 0\n'
        printf 'prefix = %s/%s\ncheckpoint = %s/%s.ck\nmax_steps = %s\n' \
            "$dir" "$1" "$dir" "$1" "$2"
    } > "$dir/$1.ini"
}
mk whole $((2 * n)) ""
mk first "$n" ""
mk second "$n" "$dir/first.ck"
for r in whole first; do
    "$run" "$dir/$r.ini" > "$dir/$r.log" 2>&1 || { cat "$dir/$r.log"; echo FAIL; exit 1; }
done
# The body log a stopped run leaves: its lines up to the checkpoint, three
# more past it, and a last line cut in the middle (its first 3 characters,
# which read as an earlier time). The restart must drop the four.
if [ -f "$dir/whole_body.csv" ]; then
    head -n $((n + 4)) "$dir/whole_body.csv" > "$dir/second_body.csv"
    sed -n "$((n + 5))p" "$dir/whole_body.csv" | cut -c1-3 | tr -d '\n' >> "$dir/second_body.csv"
fi
"$run" "$dir/second.ini" > "$dir/second.log" 2>&1 || { cat "$dir/second.log"; echo FAIL; exit 1; }
grep restarted "$dir/second.log"
ok=1
cmp "$dir/whole.ck" "$dir/second.ck" || ok=0
if [ -f "$dir/whole_body.csv" ]; then
    cmp "$dir/whole_body.csv" "$dir/second_body.csv" || ok=0
fi
if [ -f "$dir/whole_log.csv" ]; then
    awk -F, -v n="$n" 'NR > 1 && $1 > n' "$dir/whole_log.csv" | cut -d, -f1-18 > "$dir/a.txt"
    awk -F, 'NR > 1' "$dir/second_log.csv" | cut -d, -f1-18 > "$dir/b.txt"
    [ -s "$dir/a.txt" ] || ok=0
    cmp "$dir/a.txt" "$dir/b.txt" || ok=0
fi
if [ "$ok" = 1 ]; then
    echo "restart of $case ($n + $n steps against $((2 * n))${backend:+, $backend}): final checkpoints identical byte for byte"
    rm -rf "$dir"
    echo PASS
else
    echo "restart of $case: the restarted run differs (files kept in $dir)"
    echo FAIL
    exit 1
fi
