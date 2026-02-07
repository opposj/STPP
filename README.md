# STPP: Efficient and Progressive Structured Pruning via Enhanced Sparsification Paradigm

## Environment：

1. conda install Python 3.10：`conda create -n st python=3.10`
2. conda install Pytorch 2.0.1：`conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia`
2. pip install deps：`pip install -r requirements.txt`

## Command：
1. Set `--gpu`, single one is recommended
2. Set `--data_path`
3. Example to train ResNet-50 on CIFAR-100:
```bash
bash run.sh train.py --config_path=./configs/resnet_50_cifar100.yaml --gpu=0 --exp_name=temp --st_main_coef=0.5 --st_sup_coef=5 --train_way=legacy_st --dimension=w_masked --proxy_space=w_masked --task=[train,test_all_subnets] --data_path=/path/to/cifar100 --st_warmup_epochs=10 --st_auto_t=True --test_subnets=True --resume=False --save_resume=False --pretrained=null --msk_config.flops_loss_coef=0 --msk_config.target_flops=0.15 --msk_config.fix_l1_order=True --msk_config.hard_ft_epoch=40000 --msk_config.pool_size=1 --msk_config.flops_relax=0.01 --msk_config.relu_mask=False --msk_config.soft_forward=True --msk_config.iterative_pruning=True --msk_config.ip_prune_freq=400 --msk_config.ip_dw=True --msk_config.ip_dw_all=True --msk_config.width_granularity=0.01 --msk_config.ip_pool_size=16 --msk_config.ip_pool_ema=0.95 --msk_config.ip_dw_st=False --msk_config.ip_broadcast=True --msk_config.ip_all_rand_sample=True --msk_config.ip_broadcast_coef=0.1 --msk_config.fix_ch_divisor=True --msk_config.ch_divisor=1 --msk_config.ip_dw_indie_ch=True --msk_config.recalc_divisor=flops --msk_config.ip_force_ema=True --msk_config.ip_recalc_scale=4 --msk_config.ip_enforce_ch=2 \> log_example.out
```

## Result：
1. Under `.output`, the `train.log`
2. Under `.output`, the `test_all.txt`