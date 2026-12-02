import os
import sys
import time
import arguments
from tools import set_seed
from ts_train import build_net
from mycollector import PackCollector
from tools import registration_envs
curr_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(curr_path)  
sys.path.append(parent_path) 

try:
    import imageio_ffmpeg
    ffmpeg_dir = os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]
except ImportError:
    pass

import gymnasium as gym
import torch
import tianshou as ts
from tianshou.policy import DQNPolicy


def test(args, record_video=False):
    log_id = None
    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda", args.device)
    else:
        device = torch.device("cpu")
        
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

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
        'is_render': args.render,
        'render_backend': getattr(args, 'render_backend', 'pybullet'),
        'use_physics_render': getattr(args, 'use_physics', False),
        'visualize_heightmap': getattr(args, 'visualize_heightmap', False),
        'save_image': getattr(args, 'save_image', False),
        'log_dir': os.path.dirname(args.ckp) if args.ckp else None,
    }
    if args.render or getattr(args, 'save_image', False):
        test_env = IrregularPackingEnv(**env_kwargs)
        if record_video:
            import pybullet as p
            video_name = "test_packing.mp4"
            log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, video_name)
            print(f"Recording video to {video_name}...")
    else:
        num_procs = getattr(args.train, 'num_processes', 1)
        if num_procs == 1:
            test_env = IrregularPackingEnv(**env_kwargs)
        else:
            test_env = ts.env.SubprocVectorEnv([lambda: IrregularPackingEnv(**env_kwargs) for _ in range(num_procs)])

    # network & policy (exclusively DQN)
    qnet, _ = build_net(args, device)
    optim = torch.optim.Adam(qnet.parameters(), lr=args.opt.lr, eps=args.opt.eps)
    
    policy = DQNPolicy(
        model=qnet,
        optim=optim,
        discount_factor=args.train.gamma,
        estimation_step=getattr(args.train, 'n_step', 1),
        target_update_freq=getattr(args.train, 'target_update_freq', 500),
        is_double=getattr(args.train, 'double_dqn', True)
    )
    
    policy.eval()
    
    # Load checkpoint if provided, otherwise use random policy
    if args.ckp:
        try:
            checkpoint = torch.load(args.ckp, map_location=device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                # Checkpoint saved with model and optim keys
                policy.load_state_dict(checkpoint['model'])
            else:
                # Direct state dict
                policy.load_state_dict(checkpoint)
            print(f"Loaded checkpoint from {args.ckp}")
        except FileNotFoundError:
            print("No model found")
            exit()
        except RuntimeError as e:
            print(f"Error loading checkpoint: {e}")
            print("Make sure the checkpoint matches the current model architecture.")
            exit()
    else:
        print("No checkpoint provided - using RANDOM policy for baseline")

    test_collector = PackCollector(policy, test_env)

    # Evaluation with rendering support for multiple episodes
    if args.render:
        print(f"\n{'='*70}")
        print(f"  RENDERING {args.test_episode} EPISODE(S)")
        print(f"  Press Ctrl+C to stop early")
        print(f"{'='*70}\n")
    
    result = test_collector.collect(n_episode=args.test_episode, render=args.render)
    
    for i in range(args.test_episode):
        gap_str = f" | gap: {result['gaps'][i]:.3f}" if 'gaps' in result and len(result['gaps']) > i else ""
        print(f"episode {i+1}\t => \tratio: {result['ratios'][i]:.4f} \t| total: {result['nums'][i]}{gap_str}")
    print('All cases have been done!')
    print('----------------------------------------------')
    print('average space utilization: %.4f'%(result['ratio']))
    print('average put item number: %.4f'%(result['num']))
    print("standard variance: %.4f"%(result['ratio_std']))
    if 'gap' in result:
        print('average gap: %.4f (± %.4f)'%(result['gap'], result.get('gap_std', 0.0)))
    
    if args.ckp:
        from tianshou.trainer.utils import gather_info
        
        test_collector._last_test_result = result
        info = gather_info(time.time(), None, test_collector, result["rew"], result["rew_std"])
        
        log_dir = os.path.dirname(args.ckp)
        log_filename = f"{result['ratio']:.4f}_{result['ratio_std']:.4f}_{result['num']}.txt"
        log_filepath = os.path.join(log_dir, log_filename)
        
        with open(log_filepath, "w") as file:
            file.write(str(info).replace("{", "").replace("}", "").replace(", ", "\n"))
        print(f"\nSaved evaluation log to: {log_filepath}")
    
    if args.render or getattr(args, 'visualize_heightmap', False):
        print("\n" + "="*60)
        print("Visualization windows are open.")
        print("Press ENTER to close and exit...")
        print("="*60)
        input()

    if log_id is not None:
        import pybullet as p
        p.stopStateLogging(log_id)
        print("Video recording stopped.")


if __name__ == '__main__':
    import sys
    record_video = False
    if '--record' in sys.argv:
        record_video = True
        sys.argv.remove('--record')

    registration_envs()
    args = arguments.get_args()
    args.train.algo = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps  

    args.seed = 5
    print(f"dimension: {args.env.container_size}")
    test(args, record_video=record_video)
