import os
curr_path = os.path.dirname(os.path.abspath(__file__))

import argparse

from omegaconf import OmegaConf


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default="cfg/config.yaml")
    parser.add_argument('--ckp', type=str, default=None, 
                        help="Path to the model to be tested")
    parser.add_argument('--no-cuda', action='store_true',
                        help='Cuda will be enabled by default')
    parser.add_argument('--device', type=int, default=0, 
                        help='Which GPU will be called')
    parser.add_argument('--test-episode', type=int, default=1000, 
                        help='Number of episodes for evaluation')
    parser.add_argument('--render', action='store_true',
                        help='Render the environment while testing')
    parser.add_argument('--render-backend', type=str, default='pybullet',
                        choices=['pybullet'],
                        help='Rendering backend: pybullet')
    parser.add_argument('--use-physics', action='store_true',
                        help='Enable physics simulation during rendering (for irregular packing)')
    parser.add_argument('--visualize-heightmap', action='store_true',
                        help='Visualize heightmap during testing (for irregular packing)')
    parser.add_argument('--save-image', action='store_true',
                        help='Save an image of the bin at the end of each episode')
    
    args = parser.parse_args()

    try:
        args.config = os.path.join(curr_path, args.config)
        cfg = OmegaConf.load(args.config)
    except FileNotFoundError:
        print("No configuration file found")
    
    cfg.env.box_small = None
    cfg.env.box_big = None
    cfg.env.box_size_set = None
    cfg.cuda = not args.no_cuda 

    cfg = OmegaConf.merge(cfg, vars(args))

    return cfg


if __name__ == "__main__":
    args = get_args()
    print(args.train.reward_type)