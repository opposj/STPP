#! /bin/bash

# This script is used to run the ddp training w.r.t. `train.py`.
# It accepts external arguments in the following form (space before/after `--`/`\>` cannot be omitted!):
# `(OMP_NUM_THREADS=xxx )bash run.sh PYTHON_SCRIPT.py PYTHON_SCRIPT_ARGS( -- ADDITIONAL_TORCHRUN_ARGS \> NOHUP_LOG_NAME.out)`.

# Default values of TORCHRUN_ARGS, which are set by this bash script.
#   `--rdzv_backend=c10d`: the backend for elastic launch.
#   `--rdzv_endpoint=localhost:0`: the master address:port.
#   `--rdzv_id=RANDOM`: the unique rendezvous id.
#   `--nproc_per_node=AUTO`: the number of processes per node, automatically inferred from `--gpu=...`. (`=` cannot be replaced by space!)

# Other configurable arguments of torch.distributed.run that can be passed by users to change the default behavior.
#   `--nnodes=1`: the number of nodes.
#   `--rdzv_conf=""`: the configuration file for additional rendezvous parameters.
#   `--standalone`: If given, equals to `rdzv_backend=c10d, `rdzv_endpoint=localhost:29400`, `rdzv_id=str(uuid.uuid4())`
#   `--max_restarts=0`: Maximum number os restarts including failures and node changes.
#   `--monitor_interval=5`: Interval, in seconds, to monitor the state of workers.
#   `--start_method=spawn`: Multiprocessing start method to use when creating workers.
#   `--role=default`: User-defined role for the workers.
#   `--module, -m`: If given, executing with the same behavior as `python -m`.
#   `--no_python`: If given, skip prepending the training script with `python`
#   `--run_path`: If given, run the training script with `runpy.run_path`, similar to `python /abs/path/script.py`.
#   `--log_dir=None`: Log directory for torch elastic, the same directory is re-used for multiple runs.
#   `--redirects=0, -r=0`: Redirect std streams into a log file in the log directory (e.g. [-r 3] redirects both stdout+stderr for all workers, [-r 0:1,1:2] redirects stdout for local rank 0 and stderr for local rank 1).
#   `--tee=0, -t=0": Tee std streams into a log file and also to console (see --redirects for format).
#
# Note: If you want to pass `task=xxx(ARGS)`, some tedious escaping is needed, such as \''task=xxx(ARGS)'\'

# Obtain current job id, which is generated randomly.
cur_uid=$(python -c "import uuid; print(str(uuid.uuid4()))")

# Set the default values of TORCHRUN_ARGS
gpu_num=$(expr "$*" : ".*--gpu[= ]\[\?\([0-9][0-9, ]*\b\)\]\?.*" | tr ', ' '\n' | wc -l)
if [[ $gpu_num -gt 1 ]]; then
  torchrun_default_args="--rdzv_backend=c10d --rdzv_endpoint=localhost:0 --rdzv_id=$cur_uid --nproc_per_node=$gpu_num"
else
  # The default value of `--nproc_per_node` is 1 so that we do not need to specify it when using a single GPU.
  torchrun_default_args="--rdzv_backend=c10d --rdzv_endpoint=localhost:0 --rdzv_id=$cur_uid"
fi

# Using regex to get all we need
reg_exp_full='^(.*\.py) (.*) -- (.*) > (.*\.out)$'
reg_exp_no_add_torchrun_args='^(.*\.py) (.*) > (.*\.out)$'
reg_exp_no_nohup_log='^(.*\.py) (.*) -- (.*)$'
reg_exp_only_script_with_args='^(.*\.py) (.*)$'

if [[ "$*" =~ $reg_exp_full ]]; then
  script_name=${BASH_REMATCH[1]}
  script_args=${BASH_REMATCH[2]}
  additional_torchrun_args=${BASH_REMATCH[3]}
  nohup_log_name=${BASH_REMATCH[4]}

  torchrun_args="$torchrun_default_args $additional_torchrun_args"

  # Launch torchrun in the background using `nohup`.
  complete_cmd="PYTHONUNBUFFERED=1 TORCHRUN_ARGS='$torchrun_args' nohup torchrun $torchrun_args $script_name $script_args > $nohup_log_name 2>&1 &"

elif [[ "$*" =~ $reg_exp_no_add_torchrun_args ]]; then
  script_name=${BASH_REMATCH[1]}
  script_args=${BASH_REMATCH[2]}
  nohup_log_name=${BASH_REMATCH[3]}

  # Launch torchrun in the background using `nohup`.
  complete_cmd="PYTHONUNBUFFERED=1 TORCHRUN_ARGS='$torchrun_default_args' nohup torchrun $torchrun_default_args $script_name $script_args > $nohup_log_name 2>&1 &"

elif [[ "$*" =~ $reg_exp_no_nohup_log ]]; then
  script_name=${BASH_REMATCH[1]}
  script_args=${BASH_REMATCH[2]}
  additional_torchrun_args=${BASH_REMATCH[3]}

  torchrun_args="$torchrun_default_args $additional_torchrun_args"

  # Launch torchrun in the foreground.
  complete_cmd="PYTHONUNBUFFERED=1 TORCHRUN_ARGS='$torchrun_args' torchrun $torchrun_args $script_name $script_args"

elif [[ "$*" =~ $reg_exp_only_script_with_args ]]; then
  script_name=${BASH_REMATCH[1]}
  script_args=${BASH_REMATCH[2]}

  # Launch torchrun in the foreground.
  complete_cmd="PYTHONUNBUFFERED=1 TORCHRUN_ARGS='$torchrun_default_args' torchrun $torchrun_default_args $script_name $script_args"

else
  echo "Invalid arguments: $*"
  exit 1
fi

# Check the directory of the log file, if it does not exist, create it.
log_dir=$(dirname "$nohup_log_name")
if [[ ! -d $log_dir ]]; then
  mkdir -p "$log_dir"
fi

# Print the complete command and run it
echo "OMP_NUM_THREADS for this run is ${OMP_NUM_THREADS:-1}"
echo "Run the following command: $complete_cmd"
eval "$complete_cmd"
