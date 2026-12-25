eccdna_paths() {  # parse optional leading path options, then keep the remaining positional arguments
    local supported=$1
    shift
    while (($#)); do
        case "$1" in
            --data-root|--dataset-root|--results-root|--output-root|--scripts-dir)
                if (($# < 2)) || [[ $2 == --* ]]; then
                    printf 'Missing path for %s\n' "$1" >&2
                    return 2
                fi
                if [[ $1 != --data-root && $supported != *" ${1#--} "* ]]; then
                    printf 'Unsupported path option: %s\n' "$1" >&2
                    return 2
                fi
                local path
                path=$(realpath -m -- "$2") || return
                case "$1" in
                    --data-root) export ECCDNA_ROOT="$path" ;;
                    --dataset-root) ECCDNA_DATASET_OVERRIDE="$path" ;;
                    --results-root) ECCDNA_RESULTS_OVERRIDE="$path" ;;
                    --output-root) ECCDNA_OUTPUT_OVERRIDE="$path" ;;
                    --scripts-dir) ECCDNA_SCRIPTS_OVERRIDE="$path" ;;
                esac
                shift 2 ;;
            --) shift; break ;;
            *) break ;;
        esac
    done
    ECCDNA_PATH_ARGS=("$@")
}
