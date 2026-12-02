import sys
import os
curr_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(curr_path)  
sys.path.append(parent_path) 
import warnings
warnings.filterwarnings("ignore")

import time
import pprint
import shutil
import random

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import tianshou as ts
from tianshou.utils import TensorboardLogger, LazyLogger
from tianshou.data import VectorReplayBuffer, PrioritizedVectorReplayBuffer
from tianshou.trainer import OffpolicyTrainer

import arguments
from tools import *
from mycollector import PackCollector
from tianshou.policy import DQNPolicy

# Register custom environments
registration_envs()
 

def make_envs(args):

    def create_env():
        from envs.Packing.irregular_packing_env import IrregularPackingEnv
        
        dataset_name = getattr(args.env, 'irregular_dataset', 'kitchen')
        data_path = getattr(args.env, 'irregular_data_path', 'D:/data')
        dataset_path = os.path.join(data_path, dataset_name)
        
        env_kwargs = {
            'dataset_path': dataset_path,
            'bin_dimension': args.env.container_size,
            'resolution_heightmap': getattr(args.env, 'resolution_heightmap', 0.01),
            'resolution_action': getattr(args.env, 'resolution_action', 0.04),
            'num_z_rotations': getattr(args.env, 'irregular_z_rot', 4),
            'num_downfaces': getattr(args.env, 'irregular_downfaces', 6),
            'num_items': getattr(args.env, 'num_items', 100),
            'num_sample_points': getattr(args.env, 'num_sample_points', 1000),
            'k_placement': args.env.k_placement,
            'reward_type': args.train.reward_type,
            'is_render': getattr(args.env, 'is_render', False),
            'render_backend': getattr(args.env, 'render_backend', 'pybullet'),
            'use_physics_render': getattr(args.env, 'use_physics_render', False),
        }
        return IrregularPackingEnv(**env_kwargs)

    train_envs = ts.env.SubprocVectorEnv(
        [create_env for _ in range(args.train.num_processes)]
    )
    test_envs = ts.env.SubprocVectorEnv(
        [create_env for _ in range(1)]
    )
    train_envs.seed(args.seed)
    test_envs.seed(args.seed)

    return train_envs, test_envs


def build_net(args, device):
    from irregular_packing_model import IrregularShareNet, IrregularActorHead
    
    # Compute heightmap size
    heightmap_size = (
        int(np.ceil(args.env.container_size[0] / args.env.resolution_heightmap)),
        int(np.ceil(args.env.container_size[1] / args.env.resolution_heightmap))
    )
    
    feature_net = IrregularShareNet(
        k_placement=args.env.k_placement,
        heightmap_size=heightmap_size,
        embed_size=args.model.embed_dim,
        num_layers=args.model.num_layers,
        heads=args.model.heads,
        forward_expansion=args.model.forward_expansion,
        dropout=args.model.dropout,
        device=device
    ).to(device)
    
    qnet = IrregularActorHead(
        preprocess_net=feature_net,
        embed_size=args.model.embed_dim,
        device=device,
        num_atoms=1
    ).to(device)
    return qnet


def train(args):

    date = time.strftime(r'%Y.%m.%d-%H-%M-%S', time.localtime(time.time()))
    
    dataset_name = getattr(args.env, 'irregular_dataset', 'irregular')
    time_str = f"IrregularPacking_{dataset_name}_" + \
        f"{args.env.container_size[0]:.2f}-{args.env.container_size[1]:.2f}-{args.env.container_size[2]:.2f}_" + \
        f"{args.env.scheme}_{args.env.k_placement}_" + \
        f"{args.train.algo}_seed{args.seed}_{args.opt.optimizer}_{date}"

    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda", args.device)
    else:
        device = torch.device("cpu")

    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    train_envs, test_envs = make_envs(args)

    qnet = build_net(args, device)
    
    if args.opt.optimizer == 'Adam':
        optim = torch.optim.Adam(qnet.parameters(), lr=args.opt.lr, eps=args.opt.eps)
    elif args.opt.optimizer == 'RMSprop':
        optim = torch.optim.RMSprop(
            qnet.parameters(),
            lr=args.opt.lr,
            eps=args.opt.eps,
            alpha=args.opt.alpha,
        )
    else:
        raise NotImplementedError

    # DQN Policy
    policy = DQNPolicy(
        model=qnet,
        optim=optim,
        discount_factor=args.train.gamma,
        estimation_step=getattr(args.train, 'n_step', 1),
        target_update_freq=getattr(args.train, 'target_update_freq', 500),
        is_double=getattr(args.train, 'double_dqn', True)
    )
    
    # Move policy to device
    policy = policy.to(device)
    
    # Load checkpoint if provided
    start_epoch = 0
    start_env_step = 0
    start_gradient_step = 0
    log_path = None
    
    if hasattr(args, 'ckp') and args.ckp:
        try:
            print(f"Loading checkpoint from {args.ckp}")
            checkpoint = torch.load(args.ckp, map_location=device)
            
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                # Checkpoint with model and optim
                policy.load_state_dict(checkpoint['model'])
                if 'optim' in checkpoint:
                    optim.load_state_dict(checkpoint['optim'])
                    print("Loaded optimizer state")
                if 'epoch' in checkpoint:
                    start_epoch = checkpoint['epoch']
                    print(f"Resuming from epoch {start_epoch}")
                if 'env_step' in checkpoint:
                    start_env_step = checkpoint['env_step']
                    print(f"Resuming from env_step {start_env_step}")
                if 'gradient_step' in checkpoint:
                    start_gradient_step = checkpoint['gradient_step']
                    print(f"Resuming from gradient_step {start_gradient_step}")
            else:
                # Direct state dict
                policy.load_state_dict(checkpoint)
            
            # Use the same log directory as checkpoint
            log_path = os.path.dirname(os.path.abspath(args.ckp))
            time_str = os.path.basename(log_path)
            print(f"Checkpoint loaded successfully")
            print(f"Resuming into existing log directory: {log_path}")
        except Exception as e:
            print(f"Warning: Failed to load checkpoint: {e}")
            print("Starting training from scratch")
            log_path = None

    # Create new log directory if not resuming
    if log_path is None:
        log_path = './logs/' + time_str
    
    is_debug = True if sys.gettrace() else False
    if not is_debug:
        writer = SummaryWriter(log_path)
        # Checkpoint save interval (default: every epoch)
        checkpoint_interval = getattr(args.train, 'checkpoint_interval', 1)
        logger = TensorboardLogger(
            writer=writer,
            train_interval=args.log_interval,
            update_interval=args.log_interval,
            save_interval=checkpoint_interval
        )
        if start_epoch == 0:
            shutil.copy(args.config, log_path)  # config file
            if os.path.exists("irregular_packing_model.py"):
                shutil.copy("irregular_packing_model.py", log_path)
            if os.path.exists("pointnet_irregular.py"):
                shutil.copy("pointnet_irregular.py", log_path)
            shutil.copy("arguments.py", log_path)
        else:
            print(f"Skipping config backup (resuming from epoch {start_epoch})")
    else:
        logger = LazyLogger()

    # callback functions used during training
    def train_fn(epoch, env_step):
        # monitor leraning rate in tensorboard
        # writer.add_scalar('train/lr', optim.param_groups[0]["lr"], env_step)
        pass

    def save_best_fn(policy):
        if not is_debug:
            torch.save(policy.state_dict(), os.path.join(log_path, 'policy_step_best.pth'))
        else:
            pass

    def final_save_fn(policy):
        torch.save(policy.state_dict(), os.path.join(log_path, 'policy_step_final.pth'))

    def save_checkpoint_fn(epoch, env_step, gradient_step):
        if not is_debug:
            ckpt_path = os.path.join(log_path, "checkpoint.pth")
            torch.save({
                "model": policy.state_dict(), 
                "optim": optim.state_dict(),
                "epoch": epoch,
                "env_step": env_step,
                "gradient_step": gradient_step
            }, ckpt_path)
            return ckpt_path
        else:
            return None
    
    def watch(train_info):
        print("Setup test envs ...")
        policy.eval()
        test_envs.seed(args.seed)
        print("Testing agent ...")
        test_collector.reset()
        
        if hasattr(args, 'render') and args.render:
            from envs.Packing.irregular_packing_env import IrregularPackingEnv
            
            render_backend = getattr(args, 'render_backend', 'pybullet')
            dataset_name = getattr(args.env, 'irregular_dataset', 'kitchen')
            data_path = getattr(args.env, 'irregular_data_path', 'D:/data')
            dataset_path = os.path.join(data_path, dataset_name)
            
            env_kwargs = {
                'dataset_path': dataset_path,
                'bin_dimension': args.env.container_size,
                'resolution_heightmap': getattr(args.env, 'resolution_heightmap', 0.01),
                'resolution_action': getattr(args.env, 'resolution_action', 0.04),
                'num_z_rotations': getattr(args.env, 'irregular_z_rot', 4),
                'num_downfaces': getattr(args.env, 'irregular_downfaces', 6),
                'num_items': getattr(args.env, 'num_items', 100),
                'num_sample_points': getattr(args.env, 'num_sample_points', 1000),
                'k_placement': args.env.k_placement,
                'reward_type': args.train.reward_type,
                'is_render': True,
                'render_backend': render_backend,
            }
            
            test_env_single = IrregularPackingEnv(**env_kwargs)
            
            # Run one episode with rendering
            obs, _ = test_env_single.reset()
            done = False
            step_count = 0
            print(f"\\nRendering episode with {render_backend.upper()}...")
            
            while not done and step_count < 100:  # Limit steps
                # Get action from policy
                with torch.no_grad():
                    batch = ts.data.Batch(obs=[obs], info={})
                    result = policy(batch)
                    act = result.act[0]
                
                obs, reward, terminated, truncated, info = test_env_single.step(act)
                done = terminated or truncated
                step_count += 1
            
            print(f"Rendered episode complete: {step_count} steps, items packed: {info.get('counter', 'N/A')}, ratio: {info.get('ratio', 'N/A'):.4f}\\n")
            test_env_single.close()
        
        result = test_collector.collect(n_episode=1000)
        ratio = result["ratio"]
        ratio_std = result["ratio_std"]
        total = result["num"]
        print(f"The result (over {result['n/ep']} episodes): ratio={ratio}, ratio_std={ratio_std}, total={total}")
        with open(os.path.join(log_path, f"{ratio:.4f}_{ratio_std:.4f}_{total}.txt"), "w") as file:
            file.write(str(train_info).replace("{", "").replace("}", "").replace(", ", "\n"))

    # Buffer and collectors
    buffer_size = getattr(args.train, 'buffer_size', 100000)
    
    use_per = getattr(args.train, 'use_per', False)
    if use_per:
        per_alpha = getattr(args.train, 'per_alpha', 0.6)
        per_beta = getattr(args.train, 'per_beta', 0.4)
        
        buffer = PrioritizedVectorReplayBuffer(
            total_size=buffer_size, 
            buffer_num=len(train_envs),
            alpha=per_alpha,
            beta=per_beta
        )
        print(f"Using Prioritized Experience Replay: alpha={per_alpha}, beta={per_beta}")
    else:
        buffer = VectorReplayBuffer(total_size=buffer_size, buffer_num=len(train_envs))
    
    train_collector = PackCollector(policy, train_envs, buffer)
    test_collector = PackCollector(policy, test_envs)
    
    # Set epsilon for DQN exploration
    eps_train = getattr(args.train, 'eps_train', 0.1)
    eps_test = getattr(args.train, 'eps_test', 0.05)
    policy.set_eps(eps_train)
    
    # OffpolicyTrainer for DQN
    trainer = OffpolicyTrainer(
        policy,
        train_collector,
        test_collector,
        max_epoch=args.train.epoch,
        step_per_epoch=args.train.step_per_epoch,
        step_per_collect=args.train.step_per_collect,
        update_per_step=getattr(args.train, 'update_per_step', 0.1),
        episode_per_test=10,
        batch_size=args.train.batch_size,
        train_fn=train_fn,
        save_best_fn=save_best_fn,
        save_checkpoint_fn=save_checkpoint_fn,
        logger=logger,
        resume_from_log=False,
        test_in_train=False,
        verbose=True,
        show_progress=True
    )
    
    # Set start values if resuming from checkpoint
    if start_epoch > 0:
        trainer.start_epoch = start_epoch
        trainer.best_epoch = start_epoch
        print(f"Resuming training from epoch {start_epoch}, env_step {start_env_step}, gradient_step {start_gradient_step}")
    
    # Override reset() to set our checkpoint values after initialization
    original_reset = trainer.reset
    def custom_reset():
        original_reset()
        if start_epoch > 0:
            trainer.epoch = start_epoch
            trainer.env_step = start_env_step
            trainer.gradient_step = start_gradient_step
    trainer.reset = custom_reset
    
    result = trainer.run()

    final_save_fn(policy)
    pprint.pprint(f'Finished training! \n{result}')
    watch(result)


if __name__ == '__main__':
    registration_envs()
    args = arguments.get_args()
    args.train.algo = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps  

    train(args)
