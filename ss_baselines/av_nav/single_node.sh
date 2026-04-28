#!/bin/bash

export GLOG_minloglevel=2
export MAGNUM_LOG=quiet
#export MASTER_PORT=8640
export HABITAT_SIM_LOG=quiet


#python -u -m torch.distributed.launch \
#    --use_env \
#    --nproc_per_node 2 \
#    ss_baselines/av_nav/run.py \
#    --exp-config ss_baselines/av_nav/config/audionav/mp3d/train_telephone/audiogoal_depth_ddppo.yaml \
#    --model-dir data/models/ss2/mp3d/depth_ddppo \
#    CONTINUOUS True

# python -u -m torch.distributed.launch --use_env --nproc_per_node 2 --master_port 12355 ss_baselines/av_nav/run.py --exp-config ss_baselines/av_nav/config/audionav/mp3d/train_telephone/audiogoal_depth_ddppo.yaml --model-dir data/models/ss2/mp3d/depth_ddppo CONTINUOUS True

set -x
torchrun \
    --nproc_per_node 2 \
    --master_port 29501 \
    ss_baselines/av_nav/run.py \
    --exp-config ss_baselines/av_nav/config/audionav/mp3d/train_telephone/audiogoal_depth_ddppo.yaml \
    --model-dir data/models/ssnumprocessing20/mp3d/depth_ddppo \
    CONTINUOUS True