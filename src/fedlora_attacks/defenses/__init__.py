"""Post-training pruning defenses for backdoor experiments.

Import implementations from pruning_baselines, block_defenses, ims_vit, and
pure_heads. Shared reversible masks live in channel_masks. Experiment drivers
fit and select masks on clean data, then evaluate the frozen selection.
"""
