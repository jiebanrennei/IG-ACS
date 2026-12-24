"""Confidence-weighted positive trial; --sampler all restores the v1 trial."""
import sys
from train_joint_relations import main

if __name__ == '__main__':
    main(['--attack','clean','--mode','equal','--sampler','confidence']+sys.argv[1:])
